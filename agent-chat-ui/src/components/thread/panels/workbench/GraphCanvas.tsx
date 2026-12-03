/**
 * GraphCanvas — the one component that depends on AntV X6 (design C2; the
 * boundary is enforced by x6-boundary.test.ts). Swapping the canvas library
 * later touches only this file.
 *
 *   - Manhattan router with native obstacle avoidance (no edges through nodes).
 *   - Drag persists: x6 owns positions, we mirror on `node:moved`.
 *   - HTML node bodies via @antv/x6-react-shape, rendering the plain-React
 *     node/NodeCard.
 *
 * The caller passes a `positions` map (and may run ELK out-of-band); manual
 * drags round-trip through `onPositionChange`. Tool labels, card groups and
 * group colours come from the resolver props — no palette is imported here.
 */
"use client";

import React, {
  forwardRef,
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
} from "react";
import { Graph, type Node as X6Node, type Edge as X6Edge } from "@antv/x6";
import { register } from "@antv/x6-react-shape";
import { ZoomIn, ZoomOut, LayoutGrid, Scan } from "lucide-react";
import { toast } from "sonner";

import {
  isConnectionAllowed,
  wouldCreateCycle,
  describeConnectionRejection,
} from "../bottom-up/plugins/connectionRules";
import {
  NodeCard,
  NODE_W,
  NODE_H,
  type FamilyColor,
  type NodeCardData,
} from "./node/NodeCard";
import { isMultiSelectClick } from "./lib/compareSel";
import { frameView } from "./lib/reveal";
import { displayStatus } from "./lib/runStatus";
import type { ShardSummary } from "./lib/shards";
import { useLang, useT } from "@/i18n";
import { useWorkbenchCanvasT } from "@/i18n/workbench-canvas";

export { NODE_W, NODE_H };

/** 适应画布的最小缩放：低于它节点上的字就读不出来了，宁可让图超出画布左右平移。 */
const FIT_MIN_SCALE = 0.5;
/** 「适应画布」按钮是明确要看全图：允许缩得更小，长流程也能一眼看到全貌和各步状态色。 */
const FIT_BUTTON_MIN_SCALE = 0.2;
/** 右上角视图按钮列占的宽度（14px 边距 + 30px 按钮）再留 8px：取景与适应画布都把
 *  图放在它左边，免得窄停靠栏里节点压在按钮下面。 */
const CTRLS_W = 52;

export type GraphStep = { step_id: string; tool: string; params?: Record<string, unknown> };
/** A step's inputs as its card shows them: titles of the datasets it still
 *  needs, the files chosen for its own slots, and whether it has no slot and
 *  reads only upstream. */
export type NodeInputs = { missing: string[]; files: readonly string[]; upstreamOnly: boolean };
export type GraphEdge = { from: string; to: string };

export type GraphCanvasProps = {
  steps: GraphStep[];
  edges: GraphEdge[];
  positions: Record<string, { x: number; y: number }>;
  selectedStepId: string | null;
  litSet: Set<string> | null;
  nodeStatusByStep: Map<
    string,
    { status: string; queued?: boolean; error_message?: string | null; shards?: ShardSummary | null }
  >;
  dataMissingByStep: Map<string, boolean>;
  /** Steps with a pinned run, and steps whose params/inputs have changed since
   *  their last run. Both only put a badge on the card. */
  pinnedSteps?: ReadonlySet<string>;
  /** Steps whose tool was switched off in settings. Also only a badge. */
  disabledSteps?: ReadonlySet<string>;
  /** What each card says about its inputs (still needed / chosen / upstream). */
  inputsByStep?: ReadonlyMap<string, NodeInputs>;
  /** Steps to pulse: a run was refused because they lack data. */
  flashSteps?: ReadonlySet<string>;
  /** Pixels of the canvas's bottom edge covered by a drawer (the inspector).
   *  The graph is kept clear of it; 0 = nothing covers the canvas. */
  revealInset?: number;

  onNodeClick: (stepId: string) => void;
  /** A click with Ctrl, Cmd or Shift: choose or release the node for comparison
   *  instead of selecting it (D1b). Omitted → such a click selects as before. */
  onNodeToggle?: (stepId: string) => void;
  /** Steps chosen for comparison; only a marker on the card. */
  chosenSteps?: ReadonlySet<string>;
  onNodeEnter: (stepId: string) => void;
  onNodeLeave: (stepId: string) => void;
  onAddEdge: (from: string, to: string) => void;
  onPositionChange: (stepId: string, x: number, y: number) => void;
  /** Click on empty canvas — clears selection (mirrors top-down pane click). */
  onPaneClick?: () => void;
  /** Re-run auto-layout (wired to the panel's handleResetLayout). Shown as
   *  the third floating canvas control in place of a fit button. */
  onResetLayout?: () => void;

  /** Type-checked wiring (design §7.5): whether two tools may be joined and,
   *  when not, why. Omitted → the tool-pair rule table decides alone. */
  validateConnection?: (
    fromTool: string,
    toTool: string,
  ) => { ok: boolean; reason?: string };

  /** User-facing label of a tool id (connection-rejection toasts). */
  resolveLabel: (tool: string) => string;
  /** The group a tool's card is filed under (shown on the card). */
  resolveFamily: (tool: string) => string;
  /** Accent colour of a group. */
  resolveFamilyColor: (family: string) => FamilyColor;
};

type CardData = NodeCardData & { familyColor: FamilyColor };

const EDGE_MUTED = "var(--bu-text-muted, #4a5562)";
const EDGE_BRAND = "var(--bu-brand, #0d0d0d)";

/** Line attrs for an edge given its lineage state.
 *  - lit: both endpoints in the focal node's ancestor/descendant set
 *  - dimmed: a focal node is selected but this edge is outside its dataflow */
function edgeLine(lit: boolean, dimmed: boolean) {
  const stroke = lit ? EDGE_BRAND : EDGE_MUTED;
  return {
    stroke,
    strokeWidth: lit ? 2.4 : 1.8,
    strokeLinecap: "round",
    strokeLinejoin: "round",
    opacity: dimmed ? 0.14 : lit ? 1 : 0.7,
    targetMarker: { name: "classic", width: 9, height: 7, fill: stroke, stroke },
  };
}

// ── React HTML node body, registered with x6 once ────────────────────────
function GraphNodeShape({ node }: { node: X6Node }) {
  const data = node.getData<CardData>();
  return <NodeCard data={data} familyColor={data.familyColor} />;
}

let cardRegistered = false;
function ensureCardRegistered() {
  if (cardRegistered) return;
  cardRegistered = true;
  register({
    shape: "bu-card-x6",
    width: NODE_W,
    height: NODE_H,
    component: GraphNodeShape,
    ports: {
      groups: {
        in: {
          position: "left",
          attrs: {
            circle: {
              r: 5, magnet: true,
              fill: "var(--bu-brand, #0d0d0d)",
              stroke: "var(--bu-surface, #ffffff)",
              strokeWidth: 1.5,
              cursor: "crosshair",
              opacity: 0,
              style: { transition: "opacity 120ms ease-in-out" },
            },
          },
        },
        out: {
          position: "right",
          attrs: {
            circle: {
              r: 5, magnet: true,
              fill: "var(--bu-brand, #0d0d0d)",
              stroke: "var(--bu-surface, #ffffff)",
              strokeWidth: 1.5,
              cursor: "crosshair",
              opacity: 0,
              style: { transition: "opacity 120ms ease-in-out" },
            },
          },
        },
      },
      items: [
        { id: "in", group: "in" },
        { id: "out", group: "out" },
      ],
    },
  });
}

export type GraphCanvasHandle = {
  /** Convert browser client coords to graph-local (post-pan/zoom) coords. */
  clientToLocal: (clientX: number, clientY: number) => { x: number; y: number };
  /** Fit current content to viewport. */
  fit: () => void;
  /** Imperatively move nodes to the given positions and fit. Used by
   *  "Reset layout" so the relayout is applied directly to the graph
   *  (and edges re-route) without waiting on a React state round-trip.
   *  Returns the number of nodes that were found and moved. */
  applyPositions: (positions: Record<string, { x: number; y: number }>) => number;
};

export const GraphCanvas = forwardRef<GraphCanvasHandle, GraphCanvasProps>(function GraphCanvas({
  steps, edges, positions,
  selectedStepId, litSet, nodeStatusByStep, dataMissingByStep,
  pinnedSteps, disabledSteps, inputsByStep, flashSteps, revealInset = 0,
  onNodeClick, onNodeToggle, chosenSteps, onNodeEnter, onNodeLeave, onAddEdge, onPositionChange, onPaneClick,
  onResetLayout, validateConnection, resolveLabel, resolveFamily, resolveFamilyColor,
}, ref) {
  const t = useT();
  const ct = useWorkbenchCanvasT();
  // X6 mounts each node card in a React root of its own, outside LangContext,
  // so the card is handed the language in its data.
  const { lang } = useLang();
  const containerRef = useRef<HTMLDivElement | null>(null);
  const graphRef = useRef<Graph | null>(null);
  const didFitRef = useRef(false);
  // A layout handed to applyPositions before the graph had any nodes (a tab
  // built on the server arrives without positions and is laid out at once):
  // nothing moved and nothing was framed. Framed instead once the nodes land
  // where it put them — not on the first draw, which still has them stacked
  // on the origin (that used to leave a 12-step chain at 100% on one card).
  const pendingFitRef = useRef<Record<string, { x: number; y: number }> | null>(null);
  const landsPendingLayout = (nodes: readonly { id: string; x: number; y: number }[]) => {
    const p = pendingFitRef.current;
    if (!p) return false;
    const placed = nodes.filter((n) => p[n.id]);
    return placed.length > 0 && placed.every((n) => p[n.id].x === n.x && p[n.id].y === n.y);
  };
  // True while the user is actively drawing a connection. The 2s snapshot /
  // status polls and hover-driven lineage highlight all push new props that
  // re-run the sync effect below; mutating the graph (setData / fromJSON)
  // mid-drag tears down x6's in-flight edge preview — the "拖线闪烁消失" bug.
  // We freeze graph writes during the gesture and replay one sync on release.
  const interactingRef = useRef(false);
  const [resyncTick, setResyncTick] = useState(0);
  // Current zoom, shown on the view controls.
  const [zoomPct, setZoomPct] = useState(100);
  // Read by fitGraph, which is also called from mount-once handlers.
  const revealInsetRef = useRef(revealInset);
  revealInsetRef.current = revealInset;

  // Latest callbacks via ref so the once-bound graph handlers stay current.
  const handlersRef = useRef({
    onNodeClick, onNodeToggle, onNodeEnter, onNodeLeave, onAddEdge, onPositionChange, onPaneClick,
    validateConnection, resolveLabel, t,
  });
  useEffect(() => {
    handlersRef.current = {
      onNodeClick, onNodeToggle, onNodeEnter, onNodeLeave, onAddEdge, onPositionChange, onPaneClick,
      validateConnection, resolveLabel, t,
    };
  }, [onNodeClick, onNodeToggle, onNodeEnter, onNodeLeave, onAddEdge, onPositionChange, onPaneClick,
      validateConnection, resolveLabel, t]);

  // Latest steps/edges via ref so the mount-once connecting/validation
  // closures resolve a step_id → tool and the live edge set.
  const stepsRef = useRef(steps);
  const edgesRef = useRef(edges);
  useEffect(() => {
    stepsRef.current = steps;
    edgesRef.current = edges;
  }, [steps, edges]);

  // Mount graph once.
  useEffect(() => {
    if (!containerRef.current || graphRef.current) return;
    ensureCardRegistered();
    // X6 restores the container snapshot on dispose. Keep each graph instance
    // on its own host so a deferred StrictMode cleanup cannot clear a remount.
    const graphHost = document.createElement("div");
    graphHost.style.width = "100%";
    graphHost.style.height = "100%";
    containerRef.current.append(graphHost);

    const toolOf = (id: string): string | undefined =>
      stepsRef.current.find((s) => s.step_id === id)?.tool;

    // 两个工具能否衔接：有按类型派生的判定就用它（C2a），没有则退回工具对白名单。
    const ruleCheck = (ft: string, tt: string): { ok: boolean; reason?: string } =>
      handlersRef.current.validateConnection?.(ft, tt) ?? { ok: isConnectionAllowed(ft, tt) };

    // 一条 from→to 边是否可加：链路可衔接 ∩ 非自连 ∩ 不重复 ∩ 不成环。
    // validateConnection（磁吸硬拦截）与拖拽高亮共用，保证判定一致。
    const canConnect = (fromId: string, toId: string): boolean => {
      if (fromId === toId) return false;
      const ft = toolOf(fromId);
      const tt = toolOf(toId);
      if (!ft || !tt || !ruleCheck(ft, tt).ok) return false;
      if (edgesRef.current.some((e) => e.from === fromId && e.to === toId)) return false;
      if (wouldCreateCycle(edgesRef.current, fromId, toId)) return false;
      return true;
    };

    // 连线进行中：高亮合法落点、灰化非法（FR-2）。
    const applyConnectHints = (sourceId: string) => {
      const g2 = graphRef.current;
      if (!g2) return;
      for (const node of g2.getNodes()) {
        if (node.id === sourceId) continue;
        node.setData({ connectHint: canConnect(sourceId, node.id) ? "valid" : "invalid" });
      }
    };
    const clearConnectHints = () => {
      const g2 = graphRef.current;
      if (!g2) return;
      for (const node of g2.getNodes()) {
        if (node.getData<CardData>()?.connectHint != null) node.setData({ connectHint: null });
      }
    };

    const labelOfTool = (tool: string): string => handlersRef.current.resolveLabel(tool);

    // 拖线松手在一个非法落点上时：弹 toast 说明为什么连不了 + 推荐能连到哪。
    // 视觉高亮/灰化只是"暗示"，这里补一条"显式"解释（合法落点已连上 → 不打扰）。
    const explainRejectedDrop = (sourceId: string, clientX: number, clientY: number) => {
      const g2 = graphRef.current;
      if (!g2) return;
      const local = g2.clientToLocal(clientX, clientY);
      const target = g2.getNodes().find((nd) => nd.getBBox().containsPoint(local));
      if (!target) return;                          // 落在空白处：不提示
      if (canConnect(sourceId, target.id)) return;  // 合法落点（边已建）：不打扰
      const ft = toolOf(sourceId);
      const tt = toolOf(target.id);
      if (!ft || !tt) return;
      const verdict = ruleCheck(ft, tt);
      const isSelf = target.id === sourceId;
      const isDuplicate = edgesRef.current.some((e) => e.from === sourceId && e.to === target.id);
      const isCycle =
        !isDuplicate && verdict.ok &&
        wouldCreateCycle(edgesRef.current, sourceId, target.id);
      // 类型派生的理由说得出两边的具体类型，比工具对白名单的说法准，优先用。
      if (!isSelf && !isDuplicate && !isCycle && verdict.reason) {
        toast.error(verdict.reason, { duration: 6000 });
        return;
      }
      const { message, suggestion } = describeConnectionRejection(
        ft, tt, { isSelf, isDuplicate, isCycle }, labelOfTool,
        handlersRef.current.t,
      );
      toast.error(message, { description: suggestion, duration: suggestion ? 6000 : 4500 });
    };

    const g = new Graph({
      container: graphHost,
      background: { color: "transparent" },
      grid: {
        visible: true, type: "dot", size: 22,
        args: { color: "var(--bu-dot-grid, #d0d5db)", thickness: 1 },
      },
      // Wheel and trackpad scroll pan the canvas (a long chain is read by
      // scrolling sideways); Ctrl/⌘ + wheel still zooms.
      panning: { enabled: true, eventTypes: ["leftMouseDown", "mouseWheel"] },
      mousewheel: { enabled: true, modifiers: ["ctrl", "meta"] },
      autoResize: true,
      // 关掉 X6 连接时给可落点节点画的默认蓝色方框（magnet/node available）。
      // “可连接”改由 NodeCard 的 .bu-node--connectable 呈现（与 :hover 同款），
      // “不可连接”的节点变暗。className highlighter 指向未定义的空类 = 无视觉。
      highlighting: {
        magnetAvailable: { name: "className", args: { className: "bu-x6-no-hl" } },
        magnetAdsorbed: { name: "className", args: { className: "bu-x6-no-hl" } },
        nodeAvailable: { name: "className", args: { className: "bu-x6-no-hl" } },
      },
      connecting: {
        router: { name: "manhattan", args: { padding: 24, step: 18 } },
        connector: { name: "rounded", args: { radius: 14 } },
        anchor: "center",
        connectionPoint: "boundary",
        snap: { radius: 28 },
        allowBlank: false,
        allowLoop: false,
        allowMulti: false,
        // 硬拦截：链路不允许 / 自连 / 重复 / 成环的落点连不上（磁吸失败，边弹回）。
        // 从根本上防护——配合 validateMagnet 起线时 applyConnectHints 把非法下游
        // 节点变暗（合法高亮），用户拖拽时即看出哪些能连，无需任何事后弹窗提示。
        validateConnection: ({ sourceCell, targetCell }) => {
          if (!sourceCell || !targetCell) return false;
          return canConnect(sourceCell.id, targetCell.id);
        },
        // 起线即高亮：从该节点出发哪些落点合法。mouseup 一次性清除。
        // 同时拉起 interacting 闸门：拖线期间冻结来自 React 的图改动，
        // 释放后补一次 sync（避免轮询/hover 打断预览边）。
        validateMagnet: ({ cell }) => {
          interactingRef.current = true;
          const sourceId = cell.id;
          applyConnectHints(sourceId);
          document.addEventListener(
            "mouseup",
            (ev: MouseEvent) => {
              // 松手落点若非法，显式告诉用户原因 + 推荐连法（在清 hint 前判定）。
              explainRejectedDrop(sourceId, ev.clientX, ev.clientY);
              clearConnectHints();
              interactingRef.current = false;
              // 手势期间被跳过的 prop 变化（新边/状态/hover）在此一次性回放。
              setResyncTick((t) => t + 1);
            },
            { once: true },
          );
          return true;
        },
        createEdge() {
          return this.createEdge({
            attrs: {
              line: {
                stroke: "var(--bu-brand, #0d0d0d)",
                strokeWidth: 2,
                strokeLinecap: "round",
                strokeLinejoin: "round",
                strokeDasharray: "6 4",
                opacity: 0.85,
                targetMarker: {
                  name: "classic",
                  width: 9,
                  height: 7,
                  fill: "var(--bu-brand, #0d0d0d)",
                  stroke: "var(--bu-brand, #0d0d0d)",
                },
              },
            },
          });
        },
      },
    });

    g.on("scale", ({ sx }: { sx: number }) => setZoomPct(Math.round(sx * 100)));

    g.on("node:moved", ({ node }: { node: X6Node }) => {
      const pos = node.getPosition();
      handlersRef.current.onPositionChange(node.id, pos.x, pos.y);
    });

    g.on("node:click", ({ node, e }: { node: X6Node; e?: MouseEvent }) => {
      const h = handlersRef.current;
      if (h.onNodeToggle && isMultiSelectClick(e)) h.onNodeToggle(node.id);
      else h.onNodeClick(node.id);
    });

    g.on("blank:click", () => {
      handlersRef.current.onPaneClick?.();
    });

    g.on("node:mouseenter", ({ node }: { node: X6Node }) => {
      handlersRef.current.onNodeEnter(node.id);
    });

    g.on("node:mouseleave", ({ node }: { node: X6Node }) => {
      handlersRef.current.onNodeLeave(node.id);
    });

    g.on("edge:connected", ({ edge, isNew }: { edge: X6Edge; isNew: boolean }) => {
      if (!isNew) return;
      const src = edge.getSourceCellId();
      const tgt = edge.getTargetCellId();
      if (!src || !tgt) return;
      handlersRef.current.onAddEdge(src, tgt);
      // The hosting React state owns truth — drop the transient edge x6
      // just created; it will reappear in the next sync pass if accepted.
      edge.remove();
    });

    graphRef.current = g;
    return () => {
      // Null out ref synchronously so the StrictMode re-mount guard
      // `if (graphRef.current) return` still works correctly.
      graphRef.current = null;
      // Defer dispose: x6-react-shape's view teardown calls
      // root.unmount() during Graph.dispose() → Model.dispose() →
      // Collection.reset() → Scheduler.resetViews(). React 19
      // forbids root.unmount() during its own passive-effect commit
      // phase. requestAnimationFrame fires after React's commit
      // batch finishes, avoiding the race.
      requestAnimationFrame(() => {
        try {
          g.dispose();
        } catch {
          // Graph already disposed or container detached — safe to ignore.
        } finally {
          graphHost.remove();
        }
      });
    };
  }, []);

  // Sync steps/edges/positions/visual state → graph.
  useEffect(() => {
    const g = graphRef.current;
    if (!g) return;
    // Don't touch the graph while the user is mid-connection — any setData /
    // fromJSON here aborts x6's edge-drawing gesture. The release handler bumps
    // `resyncTick`, replaying this effect with the latest props once finished.
    if (interactingRef.current) return;

    const desiredNodes = steps.map((s) => {
      const family = resolveFamily(s.tool);
      const paramsCount = Object.keys(s.params ?? {}).length;
      const pos = positions[s.step_id] ?? { x: 0, y: 0 };
      const inputs = inputsByStep?.get(s.step_id);
      return {
        id: s.step_id,
        shape: "bu-card-x6",
        x: pos.x,
        y: pos.y,
        width: NODE_W,
        height: NODE_H,
        data: {
          step_id: s.step_id,
          family,
          familyColor: resolveFamilyColor(family),
          tool: s.tool,
          toolLabel: resolveLabel(s.tool),
          paramsCount,
          dimmed: !!litSet && !litSet.has(s.step_id),
          selected: s.step_id === selectedStepId,
          chosen: chosenSteps?.has(s.step_id) ?? false,
          dataMissing: dataMissingByStep.get(s.step_id) ?? false,
          runStatus: displayStatus(
            nodeStatusByStep.get(s.step_id)?.status ?? null,
            nodeStatusByStep.get(s.step_id)?.queued,
          ),
          runError: nodeStatusByStep.get(s.step_id)?.error_message ?? null,
          runShards: nodeStatusByStep.get(s.step_id)?.shards ?? null,
          pinned: pinnedSteps?.has(s.step_id) ?? false,
          disabled: disabledSteps?.has(s.step_id) ?? false,
          // Explicit nulls: setData merges, and an undefined would keep the
          // previous value.
          needInputs: inputs?.missing.length
            ? inputs.missing.join(t("common.listSeparator"))
            : null,
          inputFile: inputs?.files[0] ?? null,
          inputFileCount: inputs?.files.length ?? 0,
          upstreamOnly: inputs?.upstreamOnly ?? false,
          flash: flashSteps?.has(s.step_id) ?? false,
          lang,
        } satisfies CardData,
      };
    });

    const desiredEdges = edges.map((e, i) => {
      const lit = !!litSet && litSet.has(e.from) && litSet.has(e.to);
      const dimmed = !!litSet && !lit;
      return {
        id: `${e.from}->${e.to}-${i}`,
        source: { cell: e.from, port: "out" },
        target: { cell: e.to, port: "in" },
        zIndex: lit ? 2 : 1,
        router: { name: "manhattan", args: { padding: 24, step: 18 } },
        connector: { name: "rounded", args: { radius: 14 } },
        attrs: { line: edgeLine(lit, dimmed) },
      };
    });

    // Quick path: same node IDs + same edges → only patch data/positions.
    const liveNodes = g.getNodes();
    const liveEdges = g.getEdges();
    const liveNodeIds = new Set(liveNodes.map((n) => n.id));
    const desiredIds = new Set(desiredNodes.map((n) => n.id));
    const sameNodeSet =
      liveNodeIds.size === desiredIds.size &&
      [...desiredIds].every((id) => liveNodeIds.has(id));
    const sameEdgeSet =
      liveEdges.length === desiredEdges.length &&
      desiredEdges.every((de) =>
        liveEdges.some((le) =>
          le.getSourceCellId() === (de.source as { cell: string }).cell &&
          le.getTargetCellId() === (de.target as { cell: string }).cell,
        ),
      );

    if (sameNodeSet && sameEdgeSet) {
      for (const n of desiredNodes) {
        const node = g.getCellById(n.id) as X6Node | null;
        if (!node) continue;
        const cur = node.getPosition();
        if (cur.x !== n.x || cur.y !== n.y) node.setPosition({ x: n.x, y: n.y });
        node.setData(n.data, { silent: false });
      }
      if (landsPendingLayout(desiredNodes)) {
        pendingFitRef.current = null;
        requestAnimationFrame(() => fitGraph(FIT_MIN_SCALE));
      }
      // Re-style edges for the current lineage selection (litSet changed
      // without the node/edge set changing — e.g. user selected a node).
      for (const de of desiredEdges) {
        const src = (de.source as { cell: string }).cell;
        const tgt = (de.target as { cell: string }).cell;
        const edge = liveEdges.find(
          (le) => le.getSourceCellId() === src && le.getTargetCellId() === tgt,
        );
        if (edge) {
          edge.attr("line", de.attrs.line);
          edge.setZIndex(de.zIndex);
        }
      }
      return;
    }

    // Otherwise full rebuild. Deferred to requestAnimationFrame so x6's
    // internal React-root unmount/mount (via resetViews → ReactShapeView
    // .unmountReactComponent → root.unmount) doesn't run during React's
    // commit phase. queueMicrotask was insufficient — React 19 can still
    // process microtasks within its own scheduling checkpoint.
    requestAnimationFrame(() => {
      const g2 = graphRef.current;
      if (!g2) return;
      g2.fromJSON({ nodes: desiredNodes, edges: desiredEdges });
      // First time we render a non-empty graph, frame it — guards against
      // saved/ELK positions landing outside the default (0,0) viewport.
      const landed = landsPendingLayout(desiredNodes);
      if ((!didFitRef.current || landed) && desiredNodes.length > 0) {
        didFitRef.current = true;
        if (landed) pendingFitRef.current = null;
        fitGraph(FIT_MIN_SCALE);
      }
    });
  }, [
    steps, edges, positions, lang, t,
    selectedStepId, litSet, nodeStatusByStep, dataMissingByStep,
    pinnedSteps, disabledSteps, inputsByStep, flashSteps, chosenSteps,
    resyncTick, resolveFamily, resolveFamilyColor, resolveLabel,
  ]);

  // Keep the graph in view above a drawer over the canvas's bottom edge (the
  // inspector, `revealInset` px tall). Re-framed when a step is selected, the
  // drawer opens or closes, or a step is added — not on a manual pan or zoom,
  // nor when positions change. frameView is idempotent: a view that already
  // shows every node is left alone, so selections cannot accumulate a drift
  // (the old pan-per-selection pushed earlier nodes under the tool rail).
  // Next frame, so new nodes exist and the drawer has taken its place.
  const stepCount = steps.length;
  const selectedRef = useRef(selectedStepId);
  selectedRef.current = selectedStepId;
  const frameSelection = () => {
    const g = graphRef.current;
    const el = containerRef.current;
    if (!g || !el || interactingRef.current) return;
    const sel = selectedRef.current;
    const focus = sel ? (g.getCellById(sel) as X6Node | null) : null;
    const { sx } = g.scale();
    const { tx, ty } = g.translate();
    const next = frameView({
      nodes: g.getNodes().map((n) => n.getBBox()),
      focus: focus?.getBBox() ?? null,
      view: { scale: sx, tx, ty },
      // frameView keeps its own 24px margin; take off the rest of the column.
      width: el.clientWidth - (CTRLS_W - 24),
      height: el.clientHeight,
      inset: revealInsetRef.current,
    });
    if (!next) return;
    if (next.scale !== sx) g.scale(next.scale, next.scale);
    g.translate(next.tx, next.ty);
  };
  useEffect(() => {
    const frame = requestAnimationFrame(frameSelection);
    return () => cancelAnimationFrame(frame);
    // frameSelection reads the latest selection and inset through refs.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedStepId, revealInset, stepCount]);

  // Sync the X6 graph's internal size to the container's real dimensions
  // before fitting. The panel is mounted with `display:none` (top-down /
  // bottom-up toggle), so the graph can initialise at 0×0 and `zoomToFit`
  // would then compute against a stale size — making "Fit to view" appear
  // to do nothing. Resizing first guarantees a correct fit.
  const fitGraph = (minScale: number) => {
    const g = graphRef.current;
    const el = containerRef.current;
    if (!g || !el) return;
    const r = el.getBoundingClientRect();
    if (r.width > 0 && r.height > 0) g.resize(r.width, r.height);
    // 底部被检查器抽屉盖住的部分不算可用区域，图摆在抽屉上方。
    const inset = Math.min(revealInsetRef.current, Math.max(0, r.height - 120));
    g.zoomToFit({ padding: { top: 32, right: CTRLS_W, left: 32, bottom: 32 + inset }, maxScale: 1.0, minScale });
    // 图太宽、缩放被下限卡住时，zoomToFit 会让左右两端同时被裁掉，看不出流程从哪开始。
    // 这时改为把图的左缘对齐到画布左侧，从起点读起，向右平移浏览。
    const scale = g.scale().sx;
    if (scale <= minScale + 1e-3) {
      // getContentArea is in the cells' own (local) coordinates, which is what
      // the translate below needs; getContentBBox is already scaled and panned.
      const box = g.getContentArea();
      // 水平从起点对齐；垂直仍然居中（zoomToFit 的居中是按未被下限卡住的缩放算的，这里要重算）
      const ty = (r.height - inset - box.height * scale) / 2 - box.y * scale;
      g.translate(32 - box.x * scale, ty);
    }
  };

  // Re-fit when the canvas transitions from hidden (display:none → 0×0) to
  // visible. Both panels are always mounted and toggled via `display`
  // (index.tsx), so when the thread opens on top-down the bottom-up graph
  // first renders + auto-fits against a 0×0 box (didFitRef then blocks any
  // re-fit). Switching to bottom-up later would leave the DAG sized to nothing
  // ("steps show in the header but no graph"). A ResizeObserver re-fits on the
  // 0→visible edge.
  useEffect(() => {
    const el = containerRef.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    let wasHidden = el.getBoundingClientRect().width === 0;
    const ro = new ResizeObserver(() => {
      const w = el.getBoundingClientRect().width;
      if (wasHidden && w > 0) fitGraph(FIT_MIN_SCALE);
      wasHidden = w === 0;
    });
    ro.observe(el);
    return () => ro.disconnect();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useImperativeHandle(ref, () => ({
    clientToLocal: (clientX: number, clientY: number) => {
      const g = graphRef.current;
      if (!g) return { x: 0, y: 0 };
      const pt = g.clientToLocal({ x: clientX, y: clientY });
      return { x: pt.x, y: pt.y };
    },
    // A fit that has to stop at the readable scale shows the graph from its
    // start; the selected step (whose drawer is open) is then brought back
    // into view — entering fullscreen used to leave it off-screen.
    fit: () => {
      fitGraph(FIT_MIN_SCALE);
      frameSelection();
    },
    applyPositions: (next) => {
      const g = graphRef.current;
      if (!g) return 0;
      let moved = 0;
      g.batchUpdate(() => {
        for (const [id, p] of Object.entries(next)) {
          const node = g.getCellById(id) as X6Node | null;
          if (node) {
            node.setPosition(p.x, p.y);
            moved += 1;
          }
        }
      });
      pendingFitRef.current = moved === 0 ? next : null;
      requestAnimationFrame(() => fitGraph(FIT_MIN_SCALE));
      return moved;
    },
  }), []);

  const zoomBy = (delta: number) => {
    const g = graphRef.current;
    if (!g) return;
    g.zoom(delta);
  };
  const zoomToActual = () => graphRef.current?.zoomTo(1);

  return (
    <div style={{ width: "100%", height: "100%", position: "relative" }}>
      {/* Hover-reveal ports (figma/n8n style) — scoped to this canvas. */}
      <style>{`
        .x6-graph .x6-node:hover .x6-port-body { opacity: 1 !important; }
      `}</style>
      <div ref={containerRef} className="x6-graph" style={{ width: "100%", height: "100%" }} />

      {/* Floating view controls (top-right): zoom, the current zoom (click →
          100%), fit the whole graph, and — set apart — reset the layout. None
          on an empty canvas, which has nothing to frame. */}
      {steps.length > 0 && (
        <div className="bu-canvas-ctrls" role="group" aria-label={ct("wbCanvas.view.aria")}>
          <button
            type="button"
            className="bu-canvas-ctrls__btn"
            onClick={() => zoomBy(0.2)}
            title={t("graph.zoomIn")}
            aria-label={t("graph.zoomIn")}
          >
            <ZoomIn className="size-4" strokeWidth={1.6} />
          </button>
          <button
            type="button"
            className="bu-canvas-ctrls__btn bu-canvas-ctrls__btn--pct"
            data-testid="wb-zoom-actual"
            onClick={zoomToActual}
            title={ct("wbCanvas.view.zoom", { pct: zoomPct })}
            aria-label={ct("wbCanvas.view.zoom", { pct: zoomPct })}
          >
            {zoomPct}%
          </button>
          <button
            type="button"
            className="bu-canvas-ctrls__btn"
            onClick={() => zoomBy(-0.2)}
            title={t("graph.zoomOut")}
            aria-label={t("graph.zoomOut")}
          >
            <ZoomOut className="size-4" strokeWidth={1.6} />
          </button>
          <button
            type="button"
            className="bu-canvas-ctrls__btn"
            data-testid="wb-zoom-fit"
            onClick={() => {
              fitGraph(FIT_BUTTON_MIN_SCALE);
              frameSelection();
            }}
            title={ct("wbCanvas.view.fit")}
            aria-label={ct("wbCanvas.view.fit")}
          >
            <Scan className="size-4" strokeWidth={1.6} />
          </button>
          <button
            type="button"
            className="bu-canvas-ctrls__btn bu-canvas-ctrls__btn--sep"
            data-testid="wb-tidy-layout"
            onClick={() => onResetLayout?.()}
            title={ct("wbCanvas.view.tidy")}
            // The name stays 重置布局 / Reset layout: e2e (lib_wb.reset_layout)
            // finds the button by it.
            aria-label={t("graph.resetLayout")}
          >
            <LayoutGrid className="size-4" strokeWidth={1.6} />
          </button>
        </div>
      )}
    </div>
  );
});
