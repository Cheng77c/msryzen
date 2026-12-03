"use client";

// PROTOTYPE — Bottom-up panel migration spike, **AntV X6 variant**.
//
// X6 is purpose-built for workflow DAG editors (Alibaba uses it in DingTalk
// and Yuque). Key differences from previous attempts:
//   - Manhattan router with **native obstacle avoidance**: edges go around
//     nodes, never through, and re-route in real time as you drag.
//   - Drag persists out of the box (x6 owns positions; we mirror to React
//     state via 'node:moved' events).
//   - React HTML node bodies via @antv/x6-react-shape.
//   - Edges with arrowheads natively (attrs.line.targetMarker).
//
// ELK is still used for initial template auto-layout (no built-in DAG
// layouter in core X6); once placed, the user owns positions.

import React, {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { Graph, type Node as X6Node, type Edge as X6Edge } from "@antv/x6";
import { register } from "@antv/x6-react-shape";
import ELK, {
  type ElkNode,
  type ElkExtendedEdge,
} from "elkjs/lib/elk.bundled.js";

import {
  FAMILY_COLOR,
  NODE_W,
  NODE_H,
  CANVAS_BG,
  NODE_BG,
  NODE_BORDER,
  TEXT_INK,
  TEXT_MUTED,
  EDGE_STROKE,
  type Family,
} from "../_dag-demo/shared";

// ── Domain types ─────────────────────────────────────────────────────────

interface SpikeStep {
  step_id: string;
  tool: string;
  family: Family;
  params_count: number;
}
interface SpikeEdge {
  from: string;
  to: string;
}
interface SpikeTab {
  tab_id: string;
  title: string;
  steps: SpikeStep[];
  edges: SpikeEdge[];
  positions: Map<string, { x: number; y: number }>;
}

// ── Fixture templates ────────────────────────────────────────────────────

const TEMPLATE_A: { steps: SpikeStep[]; edges: SpikeEdge[] } = {
  steps: [
    { step_id: "convert", tool: "msconvert", family: "convert", params_count: 1 },
    { step_id: "db", tool: "philosopher-db", family: "database", params_count: 2 },
    { step_id: "search", tool: "msfragger-closed", family: "search", params_count: 16 },
    { step_id: "perc", tool: "percolator", family: "rescore", params_count: 3 },
    { step_id: "report", tool: "philosopher-report", family: "report", params_count: 10 },
  ],
  edges: [
    { from: "convert", to: "search" },
    { from: "db", to: "search" },
    { from: "search", to: "perc" },
    { from: "perc", to: "report" },
  ],
};

const TEMPLATE_B: { steps: SpikeStep[]; edges: SpikeEdge[] } = {
  steps: [
    { step_id: "convert", tool: "msconvert", family: "convert", params_count: 1 },
    { step_id: "db", tool: "philosopher-db", family: "database", params_count: 2 },
    { step_id: "search", tool: "msfragger-tmt", family: "search", params_count: 22 },
    { step_id: "perc", tool: "percolator", family: "rescore", params_count: 3 },
    { step_id: "to_pep", tool: "perc-to-pepxml", family: "rescore", params_count: 2 },
    { step_id: "report", tool: "philosopher-report", family: "report", params_count: 10 },
    { step_id: "quant", tool: "ionquant", family: "quant", params_count: 9 },
  ],
  edges: [
    { from: "convert", to: "search" },
    { from: "convert", to: "quant" },
    { from: "db", to: "search" },
    { from: "db", to: "report" },
    { from: "search", to: "perc" },
    { from: "search", to: "to_pep" },
    { from: "perc", to: "to_pep" },
    { from: "to_pep", to: "report" },
    { from: "report", to: "quant" },
  ],
};

const PALETTE_TOOLS: Array<{ id: string; tool: string; family: Family }> = [
  { id: "msfragger-open", tool: "msfragger-open", family: "search" },
  { id: "ionquant", tool: "ionquant", family: "quant" },
  { id: "philosopher-report", tool: "philosopher-report", family: "report" },
];

// ── React HTML node body, registered with x6 once at module load ────────

type CardData = {
  family: Family;
  tool: string;
  params_count: number;
};

function BuCard({ node }: { node: X6Node }) {
  const data = node.getData<CardData>();
  const palette = FAMILY_COLOR[data.family];
  return (
    <div
      style={{
        width: NODE_W,
        height: NODE_H,
        background: NODE_BG,
        border: `1px solid ${NODE_BORDER}`,
        borderRadius: 10,
        padding: "10px 12px 11px",
        fontFamily: "Inter, ui-sans-serif, system-ui, sans-serif",
        color: TEXT_INK,
        display: "flex",
        flexDirection: "column",
        gap: 4,
        boxShadow:
          "0 1px 2px rgba(20,20,19,0.04), 0 1px 1px rgba(20,20,19,0.03)",
        boxSizing: "border-box",
      }}
    >
      <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
        <span
          style={{
            width: 7,
            height: 7,
            borderRadius: 999,
            background: palette.border,
            boxShadow: `0 0 0 2.5px ${palette.soft}`,
            flexShrink: 0,
          }}
        />
        <span
          style={{
            fontSize: 10,
            fontWeight: 600,
            letterSpacing: "0.06em",
            textTransform: "uppercase",
            color: TEXT_MUTED,
          }}
        >
          {data.family}
        </span>
      </div>
      <div
        style={{
          fontFamily: 'Georgia, "Times New Roman", serif',
          fontSize: 13.5,
          fontWeight: 500,
          lineHeight: 1.2,
          letterSpacing: "-0.005em",
          whiteSpace: "nowrap",
          overflow: "hidden",
          textOverflow: "ellipsis",
        }}
      >
        {data.tool}
      </div>
      <div
        style={{
          marginTop: "auto",
          fontFamily: 'ui-monospace, "JetBrains Mono", monospace',
          fontSize: 11,
          color: TEXT_MUTED,
        }}
      >
        {data.params_count} param{data.params_count === 1 ? "" : "s"}
      </div>
    </div>
  );
}

// Module-singleton registration — guarded so HMR doesn't double-register.
let buCardRegistered = false;
function ensureBuCardRegistered() {
  if (buCardRegistered) return;
  buCardRegistered = true;
  register({
    shape: "bu-card",
    width: NODE_W,
    height: NODE_H,
    component: BuCard,
    // ports must be defined so x6 picks attach points; default port group
    // on left/right matches our left-to-right flow.
    ports: {
      groups: {
        in: {
          position: "left",
          attrs: {
            circle: {
              r: 5,
              magnet: true,
              fill: EDGE_STROKE,
              stroke: NODE_BG,
              strokeWidth: 1.5,
              cursor: "crosshair",
              // hidden by default; CSS rule below shows on node hover
              opacity: 0,
              style: { transition: "opacity 120ms ease-in-out" },
            },
          },
        },
        out: {
          position: "right",
          attrs: {
            circle: {
              r: 5,
              magnet: true,
              fill: EDGE_STROKE,
              stroke: NODE_BG,
              strokeWidth: 1.5,
              cursor: "crosshair",
              // hidden by default; CSS rule below shows on node hover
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

// ── ELK for initial layout only ──────────────────────────────────────────

const elk = new ELK();

async function runElkLayout(
  steps: SpikeStep[],
  edges: SpikeEdge[],
): Promise<Map<string, { x: number; y: number }>> {
  if (steps.length === 0) return new Map();
  const graph: ElkNode = {
    id: "root",
    layoutOptions: {
      "elk.algorithm": "layered",
      "elk.direction": "RIGHT",
      "elk.layered.nodePlacement.strategy": "NETWORK_SIMPLEX",
      "elk.spacing.nodeNode": "80",
      "elk.layered.spacing.nodeNodeBetweenLayers": "120",
    },
    children: steps.map((s) => ({ id: s.step_id, width: NODE_W, height: NODE_H })),
    edges: edges.map(
      (e, i): ElkExtendedEdge => ({
        id: `e-${i}-${e.from}-${e.to}`,
        sources: [e.from],
        targets: [e.to],
      }),
    ),
  };
  const out = await elk.layout(graph);
  const positions = new Map<string, { x: number; y: number }>();
  for (const c of out.children ?? []) {
    positions.set(c.id, { x: c.x ?? 0, y: c.y ?? 0 });
  }
  return positions;
}

// ── X6 canvas (per tab — graph instance is owned by this component) ─────

interface CanvasProps {
  tab: SpikeTab;
  onPatch: (patch: (cur: SpikeTab) => SpikeTab) => void;
  onElkTriggered: (reason: string) => void;
  pendingTemplate: { name: string; data: typeof TEMPLATE_A } | null;
  setPendingTemplate: (v: { name: string; data: typeof TEMPLATE_A } | null) => void;
}

function CanvasArea({
  tab,
  onPatch,
  onElkTriggered,
  pendingTemplate,
  setPendingTemplate,
}: CanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const graphRef = useRef<Graph | null>(null);
  // Keep the latest onPatch in a ref so the graph's event handlers (which
  // are bound once at mount) always see the current callback.
  const onPatchRef = useRef(onPatch);
  useEffect(() => {
    onPatchRef.current = onPatch;
  }, [onPatch]);

  // Mount the graph once when the container is ready.
  useEffect(() => {
    if (!containerRef.current || graphRef.current) return;
    ensureBuCardRegistered();
    const g = new Graph({
      container: containerRef.current,
      background: { color: CANVAS_BG },
      grid: { visible: true, type: "dot", size: 22, args: { color: "#bcb8a9", thickness: 1 } },
      panning: true,
      mousewheel: { enabled: true, modifiers: ["ctrl", "meta"] },
      autoResize: true,
      connecting: {
        router: { name: "manhattan", args: { padding: 16, step: 16 } },
        connector: { name: "rounded", args: { radius: 10 } },
        anchor: "center",
        connectionPoint: "boundary",
        snap: { radius: 24 },
        allowBlank: false,
        allowLoop: false,
        allowMulti: false,
        createEdge() {
          return this.createEdge({
            attrs: {
              line: {
                stroke: EDGE_STROKE,
                strokeWidth: 1.6,
                targetMarker: { name: "block", width: 10, height: 10 },
              },
            },
          });
        },
      },
    });

    // Persist position on drag end.
    g.on("node:moved", ({ node }: { node: X6Node }) => {
      const pos = node.getPosition();
      onPatchRef.current((cur) => {
        const nextPositions = new Map(cur.positions);
        nextPositions.set(node.id, pos);
        return { ...cur, positions: nextPositions };
      });
    });

    // Persist new edges drawn by the user.
    g.on("edge:connected", ({ edge, isNew }: { edge: X6Edge; isNew: boolean }) => {
      if (!isNew) return;
      const src = edge.getSourceCellId();
      const tgt = edge.getTargetCellId();
      if (!src || !tgt) return;
      onPatchRef.current((cur) => {
        if (cur.edges.some((e) => e.from === src && e.to === tgt)) return cur;
        return { ...cur, edges: [...cur.edges, { from: src, to: tgt }] };
      });
    });

    graphRef.current = g;
    return () => {
      g.dispose();
      graphRef.current = null;
    };
  }, []);

  // Sync tab data → graph. We diff: same step set + same edges + positions
  // matching → no-op (lets drag/sync stay in graph). Otherwise rebuild.
  useEffect(() => {
    const g = graphRef.current;
    if (!g) return;
    const x6Nodes = g.getNodes();
    const x6Edges = g.getEdges();
    const stepIds = new Set(tab.steps.map((s) => s.step_id));
    const x6NodeIds = new Set(x6Nodes.map((n) => n.id));

    // Quick path: if same node set, just push position updates that differ
    // (so we don't fight the user during their drag).
    const sameNodes =
      stepIds.size === x6NodeIds.size &&
      [...stepIds].every((id) => x6NodeIds.has(id));
    const sameEdges =
      tab.edges.length === x6Edges.length &&
      tab.edges.every((e) =>
        x6Edges.some(
          (xe) =>
            xe.getSourceCellId() === e.from && xe.getTargetCellId() === e.to,
        ),
      );

    if (sameNodes && sameEdges) {
      for (const s of tab.steps) {
        const pos = tab.positions.get(s.step_id);
        const node = g.getCellById(s.step_id) as X6Node | null;
        if (!pos || !node) continue;
        const cur = node.getPosition();
        if (cur.x !== pos.x || cur.y !== pos.y) node.setPosition(pos);
      }
      return;
    }

    // Full rebuild.
    g.fromJSON({
      nodes: tab.steps.map((s) => {
        const pos = tab.positions.get(s.step_id) ?? { x: 0, y: 0 };
        return {
          id: s.step_id,
          shape: "bu-card",
          x: pos.x,
          y: pos.y,
          width: NODE_W,
          height: NODE_H,
          data: {
            family: s.family,
            tool: s.tool,
            params_count: s.params_count,
          },
        };
      }),
      edges: tab.edges.map((e, i) => ({
        id: `e-${i}-${e.from}-${e.to}`,
        source: { cell: e.from, port: "out" },
        target: { cell: e.to, port: "in" },
        router: { name: "manhattan", args: { padding: 16, step: 16 } },
        connector: { name: "rounded", args: { radius: 10 } },
        attrs: {
          line: {
            stroke: EDGE_STROKE,
            strokeWidth: 1.6,
            targetMarker: { name: "block", width: 10, height: 10 },
          },
        },
      })),
    });
    // After rebuild, fit content to view (only if we have nodes).
    if (tab.steps.length > 0) {
      g.zoomToFit({ padding: 32, maxScale: 1.0, minScale: 0.5 });
    }
  }, [tab.steps, tab.edges, tab.positions]);

  // Template load
  const loadTemplate = useCallback(
    async (name: string, t: { steps: SpikeStep[]; edges: SpikeEdge[] }) => {
      const positions = await runElkLayout(t.steps, t.edges);
      onPatch((cur) => ({
        ...cur,
        title: name,
        steps: t.steps,
        edges: t.edges,
        positions,
      }));
      onElkTriggered(`template:${name}`);
    },
    [onPatch, onElkTriggered],
  );

  // Reset layout
  const resetLayout = useCallback(async () => {
    const positions = await runElkLayout(tab.steps, tab.edges);
    onPatch((cur) => ({ ...cur, positions }));
    onElkTriggered("reset");
  }, [tab.steps, tab.edges, onPatch, onElkTriggered]);

  // Palette drop — spawn at mouse coords (converted via x6 clientToLocal).
  const onDrop = useCallback(
    (event: React.DragEvent) => {
      event.preventDefault();
      const toolId = event.dataTransfer.getData("application/x-spike-tool");
      if (!toolId) return;
      const tool = PALETTE_TOOLS.find((t) => t.id === toolId);
      if (!tool || !graphRef.current) return;
      const localPos = graphRef.current.clientToLocal({
        x: event.clientX,
        y: event.clientY,
      });
      onPatch((cur) => {
        let n = 1;
        let stepId = `${tool.tool}-${n}`;
        const existing = new Set(cur.steps.map((s) => s.step_id));
        while (existing.has(stepId)) {
          n += 1;
          stepId = `${tool.tool}-${n}`;
        }
        const nextPositions = new Map(cur.positions);
        nextPositions.set(stepId, {
          x: localPos.x - NODE_W / 2,
          y: localPos.y - NODE_H / 2,
        });
        return {
          ...cur,
          steps: [
            ...cur.steps,
            {
              step_id: stepId,
              tool: tool.tool,
              family: tool.family,
              params_count: 0,
            },
          ],
          positions: nextPositions,
        };
      });
    },
    [onPatch],
  );

  const onDragOver = useCallback((event: React.DragEvent) => {
    event.preventDefault();
    event.dataTransfer.dropEffect = "copy";
  }, []);

  useEffect(() => {
    if (!pendingTemplate) return;
    if (tab.steps.length === 0) {
      void loadTemplate(pendingTemplate.name, pendingTemplate.data);
      setPendingTemplate(null);
    }
  }, [pendingTemplate, tab.steps.length, loadTemplate, setPendingTemplate]);

  return (
    <>
      <div
        style={{ flex: 1, position: "relative", overflow: "hidden" }}
        onDrop={onDrop}
        onDragOver={onDragOver}
      >
        <div
          ref={containerRef}
          style={{ width: "100%", height: "100%" }}
        />

        {tab.steps.length === 0 && (
          <div
            style={{
              position: "absolute",
              inset: 0,
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              fontSize: 13,
              color: TEXT_MUTED,
              pointerEvents: "none",
            }}
          >
            从左侧拖入工具，或点击「Load template」
          </div>
        )}

        <div
          style={{
            position: "absolute",
            top: 12,
            right: 12,
            display: "flex",
            gap: 6,
            zIndex: 10,
          }}
        >
          <button
            onClick={() => void resetLayout()}
            disabled={tab.steps.length === 0}
            style={btnStyle}
            title="Re-run ELK on the current DAG"
          >
            ⟲ Reset layout
          </button>
          <button
            onClick={() =>
              tab.steps.length === 0
                ? void loadTemplate("A", TEMPLATE_A)
                : setPendingTemplate({ name: "A", data: TEMPLATE_A })
            }
            style={btnStyle}
          >
            Load template A (5 nodes)
          </button>
          <button
            onClick={() =>
              tab.steps.length === 0
                ? void loadTemplate("B", TEMPLATE_B)
                : setPendingTemplate({ name: "B", data: TEMPLATE_B })
            }
            style={btnStyle}
          >
            Load template B (7 nodes)
          </button>
        </div>
      </div>

      {pendingTemplate && tab.steps.length > 0 && (
        <ConfirmOverwrite
          name={pendingTemplate.name}
          onOverwrite={() => {
            void loadTemplate(pendingTemplate.name, pendingTemplate.data);
            setPendingTemplate(null);
          }}
          onCancel={() => setPendingTemplate(null)}
        />
      )}
    </>
  );
}

function ConfirmOverwrite({
  name,
  onOverwrite,
  onCancel,
}: {
  name: string;
  onOverwrite: () => void;
  onCancel: () => void;
}) {
  return (
    <div
      style={{
        position: "fixed",
        inset: 0,
        background: "rgba(20,20,19,0.4)",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        zIndex: 100,
      }}
      onClick={onCancel}
    >
      <div
        onClick={(e) => e.stopPropagation()}
        style={{
          background: NODE_BG,
          padding: 20,
          borderRadius: 10,
          minWidth: 320,
          border: `1px solid ${NODE_BORDER}`,
        }}
      >
        <div style={{ fontSize: 14, fontWeight: 600, marginBottom: 6 }}>
          Tab 已有内容
        </div>
        <div style={{ fontSize: 12, color: TEXT_MUTED, marginBottom: 16 }}>
          装入 template {name} 会覆盖当前 tab 的 steps + edges + 位置。
        </div>
        <div style={{ display: "flex", gap: 8, justifyContent: "flex-end" }}>
          <button onClick={onCancel} style={btnStyle}>
            取消
          </button>
          <button
            onClick={onOverwrite}
            style={{ ...btnStyle, background: "#cc785c", color: "white" }}
          >
            覆盖
          </button>
        </div>
      </div>
    </div>
  );
}

// ── Palette + debug strip ────────────────────────────────────────────────

function Palette() {
  return (
    <aside
      style={{
        width: 180,
        background: NODE_BG,
        borderRight: `1px solid ${NODE_BORDER}`,
        padding: 12,
        display: "flex",
        flexDirection: "column",
        gap: 6,
      }}
    >
      <div
        style={{
          fontSize: 10,
          fontWeight: 600,
          letterSpacing: "0.08em",
          textTransform: "uppercase",
          color: TEXT_MUTED,
          marginBottom: 6,
        }}
      >
        Tools (drag onto canvas)
      </div>
      {PALETTE_TOOLS.map((t) => (
        <div
          key={t.id}
          draggable
          onDragStart={(e) => {
            e.dataTransfer.setData("application/x-spike-tool", t.id);
            e.dataTransfer.effectAllowed = "copy";
          }}
          style={{
            border: `1px solid ${FAMILY_COLOR[t.family].border}`,
            background: FAMILY_COLOR[t.family].soft,
            borderRadius: 6,
            padding: "8px 10px",
            fontSize: 12,
            cursor: "grab",
            userSelect: "none",
          }}
        >
          {t.tool}
        </div>
      ))}
    </aside>
  );
}

function DebugStrip({
  tab,
  tabs,
  elkRuns,
  lastTrigger,
}: {
  tab: SpikeTab;
  tabs: SpikeTab[];
  elkRuns: number;
  lastTrigger: string;
}) {
  return (
    <div
      style={{
        background: "#141413",
        color: "#f0ede4",
        padding: "6px 12px",
        fontFamily: 'ui-monospace, "JetBrains Mono", monospace',
        fontSize: 11,
        display: "flex",
        gap: 18,
        flexWrap: "wrap",
      }}
    >
      <span>active=<b>{tab.title}</b></span>
      <span>nodes=<b>{tab.steps.length}</b></span>
      <span>edges=<b>{tab.edges.length}</b></span>
      <span>elkRuns=<b style={{ color: "#5db8a6" }}>{elkRuns}</b></span>
      <span>lastTrigger=<b style={{ color: "#e8a55a" }}>{lastTrigger}</b></span>
      <span>engine=<b style={{ color: "#5db8a6" }}>AntV X6 + manhattan router</b></span>
      <span style={{ marginLeft: "auto", opacity: 0.6 }}>
        tabs:{" "}
        {tabs
          .map((t) => `${t.title}(${t.steps.length}n/${t.edges.length}e)`)
          .join(" · ")}
      </span>
    </div>
  );
}

const btnStyle: React.CSSProperties = {
  fontSize: 11,
  padding: "5px 10px",
  border: `1px solid ${NODE_BORDER}`,
  borderRadius: 6,
  background: NODE_BG,
  color: TEXT_INK,
  cursor: "pointer",
};

// ── Page ─────────────────────────────────────────────────────────────────

function makeEmptyTab(title: string): SpikeTab {
  return {
    tab_id: `tab-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
    title,
    steps: [],
    edges: [],
    positions: new Map(),
  };
}

export default function RfBuSpikePage() {
  const [tabs, setTabs] = useState<SpikeTab[]>(() => [makeEmptyTab("Untitled-1")]);
  const [activeTabId, setActiveTabId] = useState<string>(() => "");
  useEffect(() => {
    if (!activeTabId && tabs[0]) setActiveTabId(tabs[0].tab_id);
  }, [activeTabId, tabs]);

  const [elkRuns, setElkRuns] = useState(0);
  const [lastTrigger, setLastTrigger] = useState("—");
  const [pendingTemplate, setPendingTemplate] = useState<{
    name: string;
    data: typeof TEMPLATE_A;
  } | null>(null);

  const activeTab = tabs.find((t) => t.tab_id === activeTabId) ?? tabs[0];

  const patchActive = useCallback(
    (patch: (cur: SpikeTab) => SpikeTab) => {
      setTabs((cur) => cur.map((t) => (t.tab_id === activeTabId ? patch(t) : t)));
    },
    [activeTabId],
  );

  const onElkTriggered = useCallback((reason: string) => {
    setElkRuns((n) => n + 1);
    setLastTrigger(reason);
  }, []);

  const addTab = () => {
    const next = makeEmptyTab(`Untitled-${tabs.length + 1}`);
    setTabs((cur) => [...cur, next]);
    setActiveTabId(next.tab_id);
  };

  const closeTab = (tabId: string) => {
    if (tabs.length === 1) return;
    const idx = tabs.findIndex((t) => t.tab_id === tabId);
    const next = tabs.filter((t) => t.tab_id !== tabId);
    setTabs(next);
    if (tabId === activeTabId) {
      const fallback = next[Math.max(0, idx - 1)] ?? next[0];
      setActiveTabId(fallback.tab_id);
    }
  };

  if (!activeTab) return null;

  return (
    <div
      style={{
        position: "fixed",
        inset: 0,
        background: CANVAS_BG,
        display: "flex",
        flexDirection: "column",
        fontFamily: "Inter, ui-sans-serif, system-ui, sans-serif",
      }}
    >
      {/* hover-reveal ports: figma/n8n style */}
      <style>{`
        .x6-node:hover .x6-port-body { opacity: 1 !important; }
      `}</style>
      <div
        style={{
          background: NODE_BG,
          borderBottom: `1px solid ${NODE_BORDER}`,
          padding: "6px 10px",
          display: "flex",
          alignItems: "center",
          gap: 4,
        }}
      >
        <div style={{ fontSize: 12, fontWeight: 600, marginRight: 12 }}>
          rf-bu-spike (AntV X6)
        </div>
        {tabs.map((t) => {
          const active = t.tab_id === activeTabId;
          return (
            <div
              key={t.tab_id}
              onClick={() => setActiveTabId(t.tab_id)}
              style={{
                fontSize: 12,
                padding: "5px 10px",
                borderRadius: 6,
                border: `1px solid ${active ? "#cc785c" : NODE_BORDER}`,
                background: active ? "#f5e0d6" : "transparent",
                cursor: "pointer",
                display: "flex",
                alignItems: "center",
                gap: 6,
              }}
            >
              <span>{t.title}</span>
              {tabs.length > 1 && (
                <span
                  onClick={(e) => {
                    e.stopPropagation();
                    closeTab(t.tab_id);
                  }}
                  style={{ opacity: 0.5, cursor: "pointer" }}
                >
                  ×
                </span>
              )}
            </div>
          );
        })}
        <button onClick={addTab} style={btnStyle}>
          + Tab
        </button>
      </div>

      <div style={{ flex: 1, display: "flex", minHeight: 0 }}>
        <Palette />
        <div style={{ flex: 1, display: "flex", flexDirection: "column" }}>
          {/* key forces remount on tab change → fresh graph per tab */}
          <CanvasArea
            key={activeTab.tab_id}
            tab={activeTab}
            onPatch={patchActive}
            onElkTriggered={onElkTriggered}
            pendingTemplate={pendingTemplate}
            setPendingTemplate={setPendingTemplate}
          />
        </div>
      </div>

      <DebugStrip tab={activeTab} tabs={tabs} elkRuns={elkRuns} lastTrigger={lastTrigger} />
    </div>
  );
}
