// WorkbenchPanel — the one-workbench shell (design §12), behind WORKBENCH_V3.
//
// One palette derived from the runtime tool registry, filtered by family at
// its top (全部 / Top-down / Bottom-up / 分析) and grouped by each tool's
// functional tag; GraphCanvas as the canvas. The DAG round-trips as the
// thread's whole v3 graph document (C2a), so every tab shows here whichever
// panel owns it and editing one never drops the other's. The top-down
// features (fork, version history, run-to-target) come in C2b.
"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowLeft,
  ArrowRight,
  ChevronDown,
  CircleAlert,
  CircleDot,
  Maximize2,
  Minimize2,
  Play,
  RotateCw,
  Square,
  Workflow,
  X,
  type LucideIcon,
} from "lucide-react";
import { toast } from "sonner";

import { FileTreeBrowser } from "@/components/thread/file-tree-browser";
import { DATA_UNIT_DIR_EXTS } from "@/lib/data-unit";
import { useGraphDocSync } from "@/hooks/use-graph-doc-sync";
import { TabBar } from "../base/TabBar";
import {
  newIdempotencyKey,
  preflightDag,
  refusalKind,
  submitDag,
  type BadFile,
  type DagRunScope,
  type RefusedFiles,
  type SubmitDagBody,
} from "@/lib/dag-run";
import type { GraphTab } from "@/lib/graph-doc";
import { describeIssue, describeRefusal, splitIssues, uncoveredIssues } from "@/lib/submit-refusal";
import {
  loadArtifactTypes,
  type ArtifactTypeTable,
} from "@/lib/tool-registry/artifact-types";
import { isToolEnabled, schemaCache, type RegistryTool } from "@/lib/tool-registry/registry";
import { useToolRegistry } from "@/lib/tool-registry/useToolRegistry";
import { BasePanel } from "../base/BasePanel";
import { getJson, REQUEST_TIMEOUT_MS } from "@/lib/node-output";
import { Palette } from "../base/Palette";
import type { PanelPlugin, ToolSpec } from "../base/types";
import { useDagTabStatus, type NodeRunInfo, type TabRunState, type TabStatusInfo } from "../bottom-up/hooks/useDagTabStatus";
import { SyncNotices } from "./SyncNotices";
import { RefusalFiles } from "./RefusalFiles";
import { PreflightWarnings } from "./PreflightWarnings";
import { SamplesDialog } from "./SamplesDialog";
import { useTabSamples } from "./hooks/useTabSamples";
import { useSamplesT } from "@/i18n/samples";
import { useThreadConfig } from "@/hooks/useThreadConfig";
import { readRef, type TabSamples } from "@/lib/sample-manifests";
import type { DagPreflightIssue } from "@/lib/dag-run";
import { FailureSection } from "./inspector/FailureSection";
import { liveNodeIdsOf, liveSplitOf, runsOfStepKeys, withShardAggregates, type AggregatedRun } from "./lib/shards";
import { elkLayout } from "../bottom-up/lib/elk-layout";
import { makeStep, type Edge, type Step } from "../bottom-up/lib/nodeFromTool";
import {
  GraphCanvas,
  NODE_H,
  NODE_W,
  type GraphCanvasHandle,
  type NodeInputs,
} from "./GraphCanvas";
import { ComparePane } from "./inspector/ComparePane";
import { FactsSection } from "./inspector/FactsSection";
import { InputsSection } from "./inspector/InputsSection";
import { LineageSection } from "./inspector/LineageSection";
import { DiagnosticsSection } from "./inspector/DiagnosticsSection";
import { LogsSection } from "./inspector/LogsSection";
import { OutputsSection } from "./inspector/OutputsSection";
import { ParamsSection } from "./inspector/ParamsSection";
import { RunsSection, type StepRun } from "./inspector/RunsSection";
import { useNodeDetailT, type NodeDetailT } from "@/i18n/node-detail";
import { useCompareT } from "@/i18n/compare";
import { NodeSummary, pickVerdict, type RunTimes } from "./inspector/NodeSummary";
import "./inspector/node-detail.css";
import { TemplateGallery } from "./TemplateGallery";
import { CanvasEmpty } from "./CanvasEmpty";
import { AgentTabNotice, ClosedGraphsButton, ClosedGraphsList, NoOpenGraph } from "./ClosedGraphs";
import { useLifecycleT } from "@/i18n/workbench-lifecycle";
import { CANCEL_TIMEOUT_MS, RUN_LOOKUP_TIMEOUT_MS, cancelRunGroup, unfinishedGroups, type CancelRunOutcome } from "@/lib/cancel-run";
import { RunOverview } from "./RunOverview";
import { DecisionPanel } from "./DecisionPanel";
import { ExclusionRemedy } from "./ExclusionRemedy";
import { withExcluded, withRemedy, type ExclusionRemedyInfo, type GraphExcludeOutcome, type ManifestRef } from "@/lib/run-decision";
import {
  SLOTS,
  filesFor,
  missingRoles,
  slotsForStep,
  type DatasetRole,
  type TabDatasets,
} from "./lib/dataSlots";
import { forkStep } from "./lib/forkStep";
import { displayStatus, LIVE_STATUSES } from "./lib/runStatus";
import { canConnect } from "./lib/typeCompat";
import { useT, type TranslationKey } from "@/i18n";
import { useWorkbenchTabsT } from "@/i18n/workbench-tabs";
import { GraphSwitcher } from "./GraphSwitcher";
import {
  COMPARE_MAX, compareIds, compareReady, compareWithBase, nodeCompare, pruneCompare, setCompareBaseline,
  toggleChosenStep, toggleCompareTab,
  type ChosenStep, type CompareSel,
} from "./lib/compareSel";
import type { DockTabId } from "../../shell/dock-types";
import { OutcomesEmpty } from "./OutcomesEmpty";
import { useThreadOutcomes } from "./hooks/useThreadOutcomes";
import { showOutcomes } from "@/lib/thread-outcomes";
import { useRunT } from "@/i18n/run-wording";
import { dotDetail, summaryKey, type RunSummary } from "@/lib/run-summary";
import { useOtherTabRunStates } from "./hooks/useOtherTabRunStates";
import {
  pickQuickTabs,
  pruneRecent,
  readRecent,
  runStateOf,
  tabDotOf,
  touchRecent,
  writeRecent,
  type GraphTabState,
} from "./lib/graphTabs";
import { useFamilyLabel } from "../base/lib/useFamilyLabel";
import { useWorkbenchPaletteT, type WorkbenchPaletteKey } from "@/i18n/workbench-palette";

export type FamilyFilter = "all" | "top-down" | "bottom-up" | "analysis";

const FILTERS: { id: FamilyFilter; labelKey: TranslationKey; hintKey: WorkbenchPaletteKey }[] = [
  { id: "all", labelKey: "tools.filter.all", hintKey: "wbPal.filter.allHint" },
  { id: "top-down", labelKey: "workbench.filter.topdown", hintKey: "wbPal.filter.topdownHint" },
  { id: "bottom-up", labelKey: "workbench.filter.bottomup", hintKey: "wbPal.filter.bottomupHint" },
  { id: "analysis", labelKey: "workbench.filter.analysis", hintKey: "wbPal.filter.analysisHint" },
];

/** Palette groups in the order a workflow runs them; a family not listed
 *  (a workspace pack's own tag) follows in registry order. */
const FAMILY_ORDER = [
  "convert", "deconvolution", "feature", "database", "library", "search-engine", "dia",
  "rescoring", "validation", "ptm", "glyco", "quant", "report", "analysis",
];
const paletteOrder = (tools: readonly ToolSpec[]): string[] => [
  ...new Set([...FAMILY_ORDER, ...tools.map((tool) => tool.family ?? "other")]),
];

// Panel tags say where a tool shows up, not what it does: they drive the
// filter, the remaining tag names the palette group.
const PANEL_TAGS = new Set(["top-down", "bottom-up"]);
const NEUTRAL = { bg: "var(--muted)", border: "var(--fg-subtle)" };
const familyColor = () => NEUTRAL;

/** The badge a canvas tab shows: TD or BU from the tools on it, both when it
 *  mixes them, none when nothing on it is specific to either. Not the tab's
 *  `panel`: the agent files every tab it creates under bottom-up, so a
 *  top-down case's workflows all read "BU" (cai2019 preview). */
export function tabBadge(
  steps: readonly { tool: string }[],
  byName: Readonly<Record<string, RegistryTool | undefined>>,
): string {
  let td = false;
  let bu = false;
  for (const s of steps) {
    const fam = byName[s.tool]?.family ?? [];
    const isTd = fam.includes("top-down");
    const isBu = fam.includes("bottom-up");
    if (isTd && !isBu) td = true;
    if (isBu && !isTd) bu = true;
  }
  return td && bu ? "TD+BU" : td ? "TD" : bu ? "BU" : "";
}
const noop = () => {};

// The inspector's sections (docs/design/workbench-node-detail.md §3.1): four,
// grouped by the question they answer rather than by data source. BasePanel
// reads `id` and `label` for the strip and takes each body from the
// `inspector` render-prop below, so `render` is never called.
const NULL_TAB = () => null;
const inspectorTabs = (nd: NodeDetailT) => [
  { id: "overview", label: nd("nd.section.overview"), render: NULL_TAB },
  { id: "params", label: nd("nd.section.params"), render: NULL_TAB },
  { id: "run", label: nd("nd.section.run"), render: NULL_TAB },
  { id: "results", label: nd("nd.section.results"), render: NULL_TAB },
];

// One 运行 button runs the whole graph; the arrow beside it opens the scopes.
// A scoped run is anchored on the selected step and the backend prunes the DAG
// around it.
/** `verbKey` 是同一个范围的动词说法，只给「无法……」那条提示用：菜单项是标题
 *  式的（英文首字母大写），塞进句子中间不成句。 */
const SCOPES: {
  labelKey: TranslationKey;
  verbKey: TranslationKey;
  scope: DagRunScope | null;
  descKey: TranslationKey;
  Icon: LucideIcon;
}[] = [
  { labelKey: "workbench.scope.all", verbKey: "workbench.scopeVerb.all", scope: null, descKey: "workbench.scopeDesc.all", Icon: Workflow },
  { labelKey: "workbench.scope.single", verbKey: "workbench.scopeVerb.single", scope: "single", descKey: "workbench.scopeDesc.single", Icon: CircleDot },
  { labelKey: "workbench.scope.forward", verbKey: "workbench.scopeVerb.forward", scope: "forward", descKey: "workbench.scopeDesc.forward", Icon: ArrowRight },
  { labelKey: "workbench.scope.toTarget", verbKey: "workbench.scopeVerb.toTarget", scope: "to_target", descKey: "workbench.scopeDesc.toTarget", Icon: ArrowLeft },
];
const RUN_MENU_ID = "wb-run-menu";
/** What the tool rail shows: the tool palette or the template gallery. */
const RAIL_TABS = [
  { id: "tools", labelKey: "workbench.rail.tools" },
  { id: "templates", labelKey: "workbench.rail.templates" },
] as const satisfies readonly { id: string; labelKey: TranslationKey }[];
type RailTab = (typeof RAIL_TABS)[number]["id"];

/** GET /api/templates/{id}. Steps carry step_id / tool / params and, where the
 *  template has them, inputs / map_over — stored on the tab as they come. */
type TemplateDetail = {
  label?: string;
  steps: Step[];
  edges: Edge[];
  data_requirements?: GraphTab["data_requirements"];
};
/** Default height of the inspector drawer (.bu-inspector--overlay), drawn over
 *  the canvas's bottom edge; dragging its top edge changes it, kept per viewer. */
export const INSPECTOR_DEFAULT_H = 400;
const INSPECTOR_H_KEY = "wb.inspector.height";

function readInspectorHeight(): number {
  try {
    const v = Number(window.localStorage.getItem(INSPECTOR_H_KEY));
    return Number.isFinite(v) && v >= 200 ? v : INSPECTOR_DEFAULT_H;
  } catch {
    return INSPECTOR_DEFAULT_H;
  }
}

/** A run that has not settled yet: the header offers a stop while any node of
 *  the tab is in one of these. CANCEL_REQUESTED is deliberately absent — the
 *  stop has already been asked for there. ("QUEUED" is an older backend's word
 *  for PENDING; NodeCard still renders it, so it is honoured here too.) */
const LIVE_RUN_STATUSES = new Set(["RUNNING", "QUEUED", "PENDING"]);

/** The steps a run of `scope` anchored on `anchor` executes, in canvas order. */
function stepsInScope(
  steps: readonly Step[],
  edges: readonly Edge[],
  scope: DagRunScope | null,
  anchor: string | null,
): string[] {
  if (!scope || !anchor) return steps.map((s) => s.step_id);
  const reach = new Set([anchor]);
  if (scope !== "single") {
    const stack = [anchor];
    while (stack.length > 0) {
      const id = stack.pop()!;
      for (const e of edges) {
        const next = scope === "forward" ? (e.from === id ? e.to : null) : (e.to === id ? e.from : null);
        if (next && !reach.has(next)) {
          reach.add(next);
          stack.push(next);
        }
      }
    }
  }
  return steps.map((s) => s.step_id).filter((id) => reach.has(id));
}

const isFasta = (p: string) =>
  [".fasta", ".fa", ".fas"].some((ext) => p.toLowerCase().endsWith(ext));

const baseName = (p: string) => p.split("/").pop() || p;

/** Whether a graph still lacks a dataset one of its steps needs — the header's
 *  readiness pill, judged for any tab from what the document holds (the pill
 *  for the canvas's tab reads the same fields). */
export function tabNeedsData(
  tab: Pick<GraphTab, "steps" | "edges" | "raw_paths" | "fasta_path" | "annotation_path">,
  byName: Readonly<Record<string, RegistryTool | undefined>>,
): boolean {
  const steps = (tab.steps ?? []) as Step[];
  const edges = (tab.edges ?? []) as Edge[];
  const raw = tab.raw_paths ?? [];
  const data: TabDatasets = {
    raw: raw.filter((p) => !isFasta(p)),
    fasta: tab.fasta_path ?? raw.find(isFasta) ?? null,
    annotation: tab.annotation_path ?? null,
  };
  return steps.some(
    (s) => missingRoles(slotsForStep(s, byName[s.tool], steps, edges), data, s).length > 0,
  );
}

type Positions = Record<string, { x: number; y: number }>;

/** The run a step is pinned to. Stored on the step in the graph document,
 *  which keeps keys it does not know about. */
type PinnedRun = { node_id: string; output_files: string[] };
type WbStep = Step & { pinned_run?: PinnedRun };

function groupOf(t: RegistryTool | undefined): string {
  return t?.family.find((f) => !PANEL_TAGS.has(f)) ?? "other";
}

/** Palette entries for one filter, grouped by functional tag; unavailable
 *  tools stay listed (greyed, with the reason), tools switched off in
 *  settings are left out. */
export function workbenchPalette(
  tools: readonly RegistryTool[],
  filter: FamilyFilter,
  query = "",
): ToolSpec[] {
  const q = query.trim().toLowerCase();
  const matches = (t: RegistryTool) =>
    !q || [t.label, t.name, t.summary].some((s) => (s ?? "").toLowerCase().includes(q));
  return tools
    .filter((t) => isToolEnabled(t) && (filter === "all" || t.family.includes(filter)) && matches(t))
    .map((t) => ({
      id: t.name,
      label: t.label,
      family: groupOf(t),
      description: t.summary,
      ...(t.available ? {} : { unavailableReason: t.unavailable_reason ?? "unavailable" }),
    }));
}

/** One panel per conversation: everything a panel holds (the ticked graphs, the comparison it
 *  asked for) belongs to the conversation it was made in, so a switch starts it afresh instead of
 *  letting a request go out with the old graphs under the new thread id. */
type OpenDock = (id: DockTabId, params?: Record<string, string | null>) => void;

export function WorkbenchPanel({ threadId, onClose, onOpenDock }: {
  threadId?: string | null;
  onClose?: () => void;
  /** Jumps to another dock tab; the outcome entries of an empty workbench use it. */
  onOpenDock?: OpenDock;
}) {
  return <WorkbenchPanelBody key={threadId ?? ""} threadId={threadId} onClose={onClose} onOpenDock={onOpenDock} />;
}

function WorkbenchPanelBody({ threadId, onClose, onOpenDock }: {
  threadId?: string | null;
  onClose?: () => void;
  onOpenDock?: OpenDock;
}) {
  const t = useT();
  const wp = useWorkbenchPaletteT();
  const familyLabel = useFamilyLabel();
  const registry = useToolRegistry(threadId);
  const [filter, setFilter] = useState<FamilyFilter>("all");
  const [railTab, setRailTab] = useState<RailTab>("tools");
  const [toolQuery, setToolQuery] = useState("");
  const nd = useNodeDetailT();
  const cmpT = useCompareT();
  const [inspectorTabId, setInspectorTabId] = useState<string>("overview");
  const plugin = useMemo<PanelPlugin>(() => ({
    id: "workbench",
    palette: { tools: workbenchPalette(registry.tools, filter, toolQuery), templates: [], groupBy: "family" },
    // BasePanel reads `id` / `label` for the tab strip and takes the body from
    // its `inspector` render-prop, so this `render` is never called.
    inspectorTabs: inspectorTabs(nd),
    acceptedTools: new Set(registry.tools.map((tool) => tool.name)),
  }), [registry.tools, filter, toolQuery, nd]);

  const {
    doc, tabs, closedTabs, activeTabId, setActiveTabId, patchTab, markEdited, addTab, closeTab,
    reopenTab, renameTab, excludeSamples, loading, loadError, retryLoad, saveError, retrySave, saveNow, verifyStored,
    agentNotice, dismissAgentNotice, readStale, notice, dismissNotice, saveErrorDetail,
  } = useGraphDocSync(threadId ?? null);
  const lt = useLifecycleT();
  // P5-W2: what a conflict fold or the server's refusal did to this window's edits is said once.
  useEffect(() => {
    if (!notice) return;
    toast.warning(lt(`wbLife.sync.${notice.kind}`, { name: notice.title }));
    dismissNotice();
  }, [notice, dismissNotice, lt]);
  useEffect(() => {
    if (saveErrorDetail) toast.error(lt("wbLife.sync.refused", { detail: saveErrorDetail }));
  }, [saveErrorDetail, lt]);
  const st = useSamplesT();
  const { config: threadConfig } = useThreadConfig(threadId ?? null);
  const [samplesOpen, setSamplesOpen] = useState(false);
  // Pre-run warnings (they never stop a run), for the tab they were asked on.
  const [warnings, setWarnings] = useState<{ tabId: string; items: DagPreflightIssue[] } | null>(null);
  const tabsRef = useRef(tabs);
  tabsRef.current = tabs;
  // The files a refused run named (E6), for the tab it was asked on: dropped when it
  // arrives after the user moved to another tab, and cleared when the next run starts.
  const [refusal, setRefusal] = useState<
    { tabId: string; bad: BadFile[]; ok: string[]; resubmit: boolean } | null
  >(null);
  const activeTabIdRef = useRef<string | null>(null);
  activeTabIdRef.current = activeTabId;
  const [closedOpen, setClosedOpen] = useState(false);

  const activeTab = tabs.find((t) => t.tab_id === activeTabId) ?? null;
  const steps = useMemo(() => (activeTab?.steps ?? []) as WbStep[], [activeTab]);
  const edges = useMemo(() => (activeTab?.edges ?? []) as Edge[], [activeTab]);
  const positions = useMemo(() => (activeTab?.positions ?? {}) as Positions, [activeTab]);
  const selectedStepId = activeTab?.selection?.[0] ?? null;
  const selectedStep = steps.find((s) => s.step_id === selectedStepId) ?? null;
  const canvasRef = useRef<GraphCanvasHandle | null>(null);

  // ── Fullscreen ───────────────────────────────────────────────────────────
  // The workbench sits in a side panel beside the chat, which is not wide
  // enough to lay out a chain more than two or three steps deep. The
  // bottom-up panel answered that with fullscreen and design §12.2 keeps it.
  const [fullscreen, setFullscreen] = useState(false);
  useEffect(() => {
    if (!fullscreen) return;
    const onKey = (e: KeyboardEvent) => {
      // Esc closes an open inspector first; a second Esc leaves fullscreen.
      if (e.key === "Escape" && !selectedStepId) setFullscreen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [fullscreen, selectedStepId]);
  // Re-frame the graph once the canvas has resized around the toggle.
  useEffect(() => {
    const id = setTimeout(() => canvasRef.current?.fit(), 60);
    return () => clearTimeout(id);
  }, [fullscreen]);

  // Per-step run state: the inspector needs the selected step's node_id to
  // read that run's result facts. A node is tied to its tab by
  // `(panel, tab_id)`, so each tab asks for whichever panel owns it — a
  // top-down tab reading panel=bottom-up would find no rows at all.
  const liveTabIds = useMemo(() => tabs.map((t) => t.tab_id), [tabs]);
  const [statusStale, setStatusStale] = useState(false);
  // The tab's latest run on the run table, and the cancel the refusal toast reaches
  // (defined below, after the submit handler that mentions it).
  const [tabRun, setTabRun] = useState<TabRunState | null>(null);
  // The tab's display state as the back end normalises it (null: an older back end).
  const [tabInfo, setTabInfo] = useState<TabStatusInfo | null>(null);
  // The active tab's one-line run account (null: an older back end, or no answer yet).
  const [activeSummary, setActiveSummary] = useState<RunSummary | null>(null);
  const [otherSummaries, setOtherSummaries] = useState<ReadonlyMap<string, RunSummary>>(() => new Map());
  const cancelRunsRef = useRef<(group?: string) => Promise<void>>(async () => {});
  // `rawByStep` is what the backend keeps: one entry per node, so a step that
  // fans out is there as `step[shard]` per shard. `nodeByStep` is what the
  // canvas, inspector and lineage read: one entry per step, shards folded in.
  // Stop and the stale check keep reading the raw map.
  const rawByStep = useDagTabStatus(
    threadId ?? null,
    activeTabId,
    liveTabIds,
    0,
    null,
    activeTab?.panel ?? "bottom-up",
    setStatusStale,
    setTabRun,
    setTabInfo,
    setActiveSummary,
  );
  const nodeByStep = useMemo(() => withShardAggregates(rawByStep), [rawByStep]);
  // A pinned step can have no node in this tab at all. Read its exact source
  // node, never the source tab's latest run or the graph's cached file paths.
  const pinnedNodeId = selectedStep?.pinned_run?.node_id ?? null;
  const pinnedTarget = JSON.stringify([activeTabId, selectedStepId, pinnedNodeId]);
  const pinnedTargetRef = useRef(pinnedTarget);
  pinnedTargetRef.current = pinnedTarget;
  const [pinnedSource, setPinnedSource] = useState<{
    target: string; run: AggregatedRun; times: RunTimes;
  } | null>(null);
  useEffect(() => {
    setPinnedSource(null);
    if (!pinnedNodeId) return;
    const ctl = new AbortController();
    void getJson(
      `/api/nodes?node_ids=${encodeURIComponent(pinnedNodeId)}`,
      ctl.signal,
      REQUEST_TIMEOUT_MS,
    ).then((result) => {
      if (ctl.signal.aborted || pinnedTargetRef.current !== pinnedTarget || !result.ok) return;
      const body = result.body as { nodes?: Array<{
        node_id: string; status: string; output_files?: string[];
        error_code?: string | null; error_message?: string | null;
        metadata?: { resolved_inputs?: NodeRunInfo["resolved_inputs"] };
      } & RunTimes> } | null;
      const node = Array.isArray(body?.nodes)
        ? body.nodes.find((n) => n?.node_id === pinnedNodeId)
        : undefined;
      if (!node || typeof node.status !== "string" || !Array.isArray(node.output_files) ||
          !node.output_files.every((f) => typeof f === "string")) return;
      setPinnedSource({
        target: pinnedTarget,
        run: {
          node_id: node.node_id, status: node.status, output_files: node.output_files,
          error_code: node.error_code ?? null, error_message: node.error_message ?? null,
          resolved_inputs: node.metadata?.resolved_inputs ?? [],
          shards: null, failures: [], node_ids: [node.node_id],
        },
        times: {
          submitted_at: node.submitted_at ?? null,
          started_at: node.started_at ?? null,
          finished_at: node.finished_at ?? null,
        },
      });
    }).catch(() => {
      /* superseded or unreadable — do not substitute another run */
    });
    return () => ctl.abort();
  }, [pinnedNodeId, pinnedTarget]);
  const selectedPinnedSource = pinnedSource?.target === pinnedTarget ? pinnedSource : null;
  const selectedRun = pinnedNodeId
    ? selectedPinnedSource?.run ?? null
    : selectedStepId ? nodeByStep.get(selectedStepId) ?? null : null;
  const selectedNodeId = selectedRun?.node_id ?? null;
  const inspectorResultKey = JSON.stringify([activeTabId, selectedStepId, pinnedNodeId, selectedNodeId]);
  // Every key the backend holds for the selected step (itself, or its shards).
  const selectedStepKeysJoined = selectedStepId
    ? runsOfStepKeys(selectedStepId, rawByStep).map(([key]) => key).join("\n")
    : "";
  const selectedStepKeys = useMemo(
    () => (selectedStepKeysJoined ? selectedStepKeysJoined.split("\n") : []),
    [selectedStepKeysJoined],
  );

  // ── Graph switching: quick tabs + the "All graphs" panel ───────────────────
  const wt = useWorkbenchTabsT();
  const [switcherOpen, setSwitcherOpen] = useState(false);
  // Recently used graphs, newest first (localStorage, per thread).
  const [recent, setRecent] = useState<string[]>([]);
  useEffect(() => setRecent(readRecent(threadId)), [threadId]);
  useEffect(() => {
    if (!activeTabId) return;
    setRecent((prev) => {
      if (prev[0] === activeTabId) return prev;
      const next = touchRecent(prev, activeTabId);
      writeRecent(threadId, next);
      return next;
    });
    // Recorded per activation; threadId only names where to store it.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeTabId]);
  // Graphs closed elsewhere (the agent, another window) leave the list once
  // this thread's document has loaded. Keyed on `loading` alone: right after a
  // thread switch the previous thread's document is still in hand, and pruning
  // against it would empty the new thread's list.
  useEffect(() => {
    if (loading || !doc) return;
    const live = new Set(tabs.map((x) => x.tab_id));
    setRecent((prev) => {
      const next = pruneRecent(prev, live);
      if (next.length === prev.length) return prev;
      writeRecent(threadId, next);
      return next;
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [loading]);

  const onOtherSummaries = useCallback((next: ReadonlyMap<string, RunSummary>) => {
    setOtherSummaries((prev) => {
      const same = prev.size === next.size &&
        [...next].every(([id, v]) => summaryKey(prev.get(id) ?? null) === summaryKey(v));
      return same ? prev : next;
    });
  }, []);
  const otherRunStates = useOtherTabRunStates(threadId, tabs, activeTabId, onOtherSummaries);
  const activeRunState = useMemo(
    () => runStateOf(nodeByStep, new Set(steps.map((s) => s.step_id)), tabInfo?.tab_state),
    [nodeByStep, steps, tabInfo],
  );
  const needsDataByTab = useMemo(
    () => new Map(tabs.map((x) => [x.tab_id, tabNeedsData(x, registry.byName)])),
    [tabs, registry.byName],
  );
  const tabStateOf = useCallback(
    (tabId: string): GraphTabState => {
      const isActive = tabId === activeTabId;
      const live = isActive
        ? tabRun?.state === "NEEDS_DECISION" ? "decision" : activeRunState
        : otherRunStates.get(tabId);
      const summary = isActive ? activeSummary : otherSummaries.get(tabId);
      const hasSteps = (tabs.find((x) => x.tab_id === tabId)?.steps ?? []).length > 0;
      return tabDotOf(live, summary, hasSteps, needsDataByTab.get(tabId) === true);
    },
    [activeTabId, activeRunState, otherRunStates, needsDataByTab, tabRun, activeSummary, otherSummaries, tabs],
  );
  const rt = useRunT();
  const tabDetailOf = useCallback(
    (tabId: string): string | null =>
      dotDetail(tabStateOf(tabId), tabId === activeTabId ? activeSummary : otherSummaries.get(tabId) ?? null, rt),
    [tabStateOf, activeTabId, activeSummary, otherSummaries, rt],
  );
  // Graphs ticked for comparison (D1). Local: the graph document is the shared,
  // versioned write channel and is not touched by a transient choice (§5.1).
  const [compareSel, setCompareSel] = useState<CompareSel | null>(null);
  useEffect(() => setCompareSel((prev) => pruneCompare(prev, tabs)), [tabs]);
  const comparing = compareReady(compareSel) ? compareSel : null;
  // Nodes chosen on the canvas (D1b): steps of the active graph, by step id. Local,
  // like the ticked graphs; a switch of graph drops both the choice and a node
  // comparison, whose nodes belong to the graph that was left.
  const [chosenSteps, setChosenSteps] = useState<string[]>([]);
  useEffect(() => {
    setChosenSteps([]);
    setCompareSel((prev) => (prev?.kind === "nodes" ? null : prev));
  }, [activeTabId]);
  // True when the last choosing was refused because six nodes are chosen already.
  const [chosenFull, setChosenFull] = useState(false);
  const chosenSet = useMemo(() => new Set(chosenSteps), [chosenSteps]);
  const chosenInfo = useMemo<ChosenStep[]>(
    () => chosenSteps.flatMap((id) => {
      const st = steps.find((x) => x.step_id === id);
      if (!st) return [];
      const run = nodeByStep.get(id);
      return [{ stepId: id, tool: st.tool, nodeId: run?.node_id ?? null, sharded: !!run?.shards }];
    }),
    [chosenSteps, steps, nodeByStep],
  );
  const nodeCmp = useMemo(() => nodeCompare(chosenInfo), [chosenInfo]);
  // A member's run starting or ending asks for the numbers again; nothing is polled.
  const stepOfNode = useCallback(
    (nodeId: string) => steps.find((x) => nodeByStep.get(x.step_id)?.node_id === nodeId)?.step_id ?? null,
    [steps, nodeByStep],
  );
  // A step that was removed leaves the choice; a node comparison whose node is no longer
  // the one the canvas shows (the step was run again or removed) is closed, like a switch of
  // graph: pressing the button again asks for the new run.
  useEffect(() => {
    setChosenSteps((prev) => {
      const kept = prev.filter((id) => steps.some((x) => x.step_id === id));
      return kept.length === prev.length ? prev : kept;
    });
    setCompareSel((prev) =>
      prev?.kind === "nodes" && prev.nodeIds.some((id) => !stepOfNode(id)) ? null : prev);
  }, [steps, stepOfNode]);
  const toggleChosen = useCallback((id: string) => {
    const full = !chosenSteps.includes(id) && chosenSteps.length >= COMPARE_MAX;
    setChosenFull(full);
    if (!full) setChosenSteps(toggleChosenStep(chosenSteps, id));
  }, [chosenSteps]);
  const compareRefresh = comparing
    ? compareIds(comparing).map((id) => {
        if (comparing.kind === "nodes") {
          const sid = stepOfNode(id);
          return sid && LIVE_STATUSES.has(nodeByStep.get(sid)?.status ?? "") ? "1" : "0";
        }
        return tabStateOf(id) === "running" ? "1" : "0";
      }).join("")
    : "";
  const closeCompare = useCallback(() => {
    setCompareSel(null);
    setInspectorTabId((cur) => (cur === "compare" ? "overview" : cur));
  }, []);
  const openCompare = useCallback(() => setInspectorTabId("compare"), []);
  const quickTabs = useMemo(
    () => pickQuickTabs(tabs, recent, activeTabId),
    [tabs, recent, activeTabId],
  );

  // Closing a graph marks it closed at once (nothing is deleted); the toast and
  // the 已关闭的流程 list both reopen it through reopenTab, with its nodes, runs
  // and products as they were. The offer goes away with the thread it belongs to:
  // undone after a thread switch it would land in the other thread's document.
  const closeToasts = useRef<Array<string | number>>([]);
  useEffect(() => {
    const ids = closeToasts.current;
    return () => {
      ids.forEach((id) => toast.dismiss(id));
      ids.length = 0;
    };
  }, [threadId]);
  const closeGraph = useCallback(
    (tabId: string) => {
      const closed = tabs.find((x) => x.tab_id === tabId);
      if (!closed) return;
      closeTab(tabId, closed.panel);
      setRecent((prev) => {
        const next = prev.filter((x) => x !== tabId);
        writeRecent(threadId, next);
        return next;
      });
      const wasActive = tabId === activeTabId;
      const toastId = toast(wt("wbTabs.closed", { name: closed.title }), {
        action: {
          label: wt("wbTabs.undo"),
          // A graph that was not on the canvas comes back without taking it over.
          onClick: () => reopenTab(tabId, wasActive, closed.panel),
        },
      });
      closeToasts.current.push(toastId);
    },
    [tabs, activeTabId, closeTab, reopenTab, threadId, wt],
  );

  const pushTab = useCallback(
    (next: Partial<{
      steps: WbStep[];
      edges: Edge[];
      selection: string[];
      positions: Positions;
      runs: GraphTab["runs"];
      raw_paths: string[];
      fasta_path: string | null;
      annotation_path: string | null;
      samples: TabSamples | null;
    }>) => {
      if (activeTabId) patchTab(activeTabId, next as never);
    },
    [activeTabId, patchTab],
  );

  // P3-D2 (P5): the failed samples into a tab's exclusion list, as an edit of the local document
  // that the one save channel writes (it also carries any unsaved edit of the same tab).
  const excludeFromGraph = useCallback(
    (tabId: string, samples: string[], run: ManifestRef | null) => {
      const tab = tabsRef.current.find((x) => x.tab_id === tabId);
      const cur = (tab as { samples?: { excluded?: string[] } } | undefined)?.samples;
      const next = withExcluded(cur as never, run, samples);
      if (!next.ok) return { outcome: next.outcome as GraphExcludeOutcome };
      return excludeSamples(tabId, samples, run!);
    },
    [excludeSamples],
  );
  const exclusionDeps = useMemo(
    () => ({ exclude: excludeFromGraph }),
    [excludeFromGraph],
  );
  // an exclusion the graph does not hold, per tab: one tab's outcome never touches another's
  const [remedies, setRemedies] = useState<Record<string, ExclusionRemedyInfo>>({});
  const setRemedy = useCallback((tabId: string, info: ExclusionRemedyInfo | null) => {
    setRemedies((prev) => withRemedy(prev, tabId, info));
  }, []);

  const addTool = useCallback(
    (toolId: string, at?: { x: number; y: number }) => {
      const schema = schemaCache.get(toolId)?.params_schema ?? null;
      const step = makeStep(toolId, schema, new Set(steps.map((s) => s.step_id)));
      const xs = Object.values(positions).map((p) => p.x);
      const pos = at ?? { x: xs.length > 0 ? Math.max(...xs) + NODE_W + 120 : 0, y: 0 };
      pushTab({
        steps: [...steps, step],
        selection: [step.step_id],
        positions: { ...positions, [step.step_id]: pos },
      });
    },
    [steps, positions, pushTab],
  );

  const handleAddEdge = useCallback(
    (from: string, to: string) => {
      // GraphCanvas has already refused self / duplicate / cyclic / off-rule edges.
      if (edges.some((e) => e.from === from && e.to === to)) return;
      pushTab({ edges: [...edges, { from, to }] });
    },
    [edges, pushTab],
  );

  // The artifact type table backs type-checked wiring. Until it answers,
  // canConnect falls back to the tool-pair rule table on its own.
  const [artifactTypes, setArtifactTypes] = useState<ArtifactTypeTable>({});
  useEffect(() => {
    let cancelled = false;
    void loadArtifactTypes().then((t) => {
      if (!cancelled) setArtifactTypes(t);
    });
    return () => {
      cancelled = true;
    };
  }, []);

  const validateConnection = useCallback(
    (fromTool: string, toTool: string) =>
      canConnect(fromTool, toTool, registry.byName, artifactTypes, t),
    [registry.byName, artifactTypes, t],
  );

  const resolveLabel = useCallback(
    (tool: string) => registry.byName[tool]?.label ?? tool,
    [registry.byName],
  );
  const compareTitles = useMemo(
    () => comparing?.kind === "nodes"
      ? Object.fromEntries(comparing.nodeIds.map((id) => {
          const sid = stepOfNode(id);
          const st = steps.find((x) => x.step_id === sid);
          return [id, st ? `${resolveLabel(st.tool)} · ${st.step_id}` : id];
        }))
      : Object.fromEntries(tabs.map((x) => [x.tab_id, x.title])),
    [tabs, comparing, steps, stepOfNode, resolveLabel],
  );
  const resolveFamily = useCallback(
    (tool: string) => groupOf(registry.byName[tool]),
    [registry.byName],
  );

  // ── Run ──────────────────────────────────────────────────────────────────
  // The bottom-up panel's submit path, reused verbatim: preflight, then POST
  // /dag/submit. A scoped run names the step it is anchored on and the backend
  // prunes the DAG around it — reusing the upstream's finished products for
  // single/forward, and actually re-running the ancestors for to_target.
  const tabRawPaths = useMemo(
    () => (activeTab?.raw_paths ?? []) as string[],
    [activeTab],
  );
  const tabSamples = useMemo(() => readRef(activeTab?.samples), [activeTab?.samples]);
  const samplesState = useTabSamples(tabSamples);
  const fastaPath = activeTab?.fasta_path ?? null;
  const annotationPath = activeTab?.annotation_path ?? null;

  // ── Datasets ─────────────────────────────────────────────────────────────
  // Chosen per tab, not per thread: two tabs comparing two samples must not
  // see each other's files. They are picked on the step that reads them (the
  // inspector's Inputs tab), but stored once for the whole tab. Reading outside
  // the workspace needs no grant, so picking a file only writes it into the tab.
  const [picking, setPicking] = useState<DatasetRole | null>(null);

  // Esc closes the inspector (a second Esc then leaves fullscreen) — not while
  // the file picker is up, and not from inside a field being edited.
  useEffect(() => {
    if (!selectedStepId || picking) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      const t = e.target as HTMLElement | null;
      if (t && (t.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(t.tagName))) return;
      pushTab({ selection: [] });
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [selectedStepId, picking, pushTab]);

  const addDatasets = useCallback(
    async (role: DatasetRole, paths: readonly string[]) => {
      if (paths.length === 0) return;
      let added: readonly string[] = paths.slice(0, 1);
      if (role === "raw") {
        added = paths.filter((p) => !tabRawPaths.includes(p));
        if (added.length === 0) return;
        pushTab({ raw_paths: [...tabRawPaths, ...added] });
      } else if (role === "fasta") {
        pushTab({ fasta_path: paths[0] });
      } else {
        pushTab({ annotation_path: paths[0] });
      }
      toast.success(
        added.length === 1
          ? t("workbench.added", { name: baseName(added[0]) })
          : t("workbench.addedMany", { count: added.length }),
      );
    },
    [tabRawPaths, pushTab, t],
  );

  const removeDataset = useCallback(
    (role: DatasetRole, path: string) => {
      if (role === "raw") {
        pushTab({ raw_paths: tabRawPaths.filter((p) => p !== path) });
      } else if (role === "fasta") {
        // A tab from before fasta_path existed keeps its FASTA in raw_paths.
        pushTab({
          fasta_path: null,
          ...(tabRawPaths.includes(path)
            ? { raw_paths: tabRawPaths.filter((p) => p !== path) }
            : {}),
        });
      } else {
        pushTab({ annotation_path: null });
      }
    },
    [tabRawPaths, pushTab],
  );

  // The tab's datasets, read the way submit reads them: a tab from before
  // fasta_path existed still carries its FASTA inside raw_paths.
  const tabData = useMemo<TabDatasets>(
    () => ({
      // A graph that uses a sample manifest runs the manifest's switched-on rows.
      raw: tabSamples ? samplesState.files : tabRawPaths.filter((p) => !isFasta(p)),
      fasta: fastaPath ?? tabRawPaths.find(isFasta) ?? null,
      annotation: annotationPath,
    }),
    [tabRawPaths, fastaPath, annotationPath, tabSamples, samplesState.files],
  );

  // A run the agent starts takes its datasets as run inputs — the FASTA is
  // injected into the search step's params — and records them on the run, not
  // on the tab. The tab then lacked them, and the header reported datasets
  // missing while that very run was going. Adopt what the latest run was given
  // for whichever the tab lacks, once per run, so the tab holds what its run
  // used and a run started from here submits it too.
  const runNodeIds = useMemo(
    () => [...rawByStep.values()].map((n) => n.node_id).sort().join(","),
    [rawByStep],
  );
  const adoptedRunRef = useRef<string | null>(null);
  const activePanel = activeTab?.panel ?? "bottom-up";
  const tabHasFasta = Boolean(tabData.fasta);
  // A graph on a manifest has its spectra from the manifest, not from the tab: while the rows
  // are still being read they are not "missing", and an earlier run's files must not be written
  // over the graph's own list (it comes back when the graph is taken off the manifest).
  const tabHasRaw = tabSamples ? true : tabData.raw.length > 0;
  const onManifestRef = useRef(false);
  onManifestRef.current = Boolean(tabSamples);
  useEffect(() => {
    if (!threadId || !activeTabId || (tabHasFasta && tabHasRaw)) return;
    let cancelled = false;
    void (async () => {
      try {
        const qs = new URLSearchParams({
          thread_id: threadId,
          tab_id: activeTabId,
          panel: activePanel,
        });
        const r = await fetch(`/api/dag-tab-runs?${qs}`, { cache: "no-store" });
        if (cancelled || !r.ok) return;
        const { runs } = (await r.json()) as {
          runs?: {
            run_id: string;
            metadata?: { fasta_path?: string | null; raw_paths?: string[] | null } | null;
          }[];
        };
        const latest = runs?.[0];
        const meta = latest?.metadata;
        if (cancelled || !latest || !meta || adoptedRunRef.current === latest.run_id) return;
        adoptedRunRef.current = latest.run_id;
        const adopt: { fasta_path?: string; raw_paths?: string[] } = {};
        if (!tabHasFasta && meta.fasta_path) adopt.fasta_path = meta.fasta_path;
        if (!tabHasRaw && !onManifestRef.current && meta.raw_paths?.length) adopt.raw_paths = meta.raw_paths;
        if (Object.keys(adopt).length > 0) pushTab(adopt);
      } catch {
        // No run history to read: nothing to adopt.
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [threadId, activeTabId, activePanel, tabHasFasta, tabHasRaw, runNodeIds, pushTab]);

  // Which datasets each step asks for, and which of those the tab still lacks.
  // Judged against the TAB's files — they are all a run submits — and
  // the step's own params, which may already name the file (a FASTA written
  // into msfragger's database_path).
  const slotsByStep = useMemo(
    () =>
      new Map(
        steps.map((s) => [s.step_id, slotsForStep(s, registry.byName[s.tool], steps, edges)]),
      ),
    [steps, edges, registry.byName],
  );
  const missingByStep = useMemo(() => {
    const stepById = new Map(steps.map((s) => [s.step_id, s]));
    return new Map(
      [...slotsByStep].map(([id, slots]) => [
        id,
        missingRoles(slots, tabData, stepById.get(id)),
      ]),
    );
  }, [slotsByStep, tabData, steps]);
  const dataMissingByStep = useMemo(
    () => new Map([...missingByStep].map(([id, roles]) => [id, roles.length > 0])),
    [missingByStep],
  );
  const inputsByStep = useMemo(() => {
    const m = new Map<string, NodeInputs>();
    for (const s of steps) {
      const slots = slotsByStep.get(s.step_id) ?? [];
      m.set(s.step_id, {
        missing: (missingByStep.get(s.step_id) ?? []).map((r) => t(SLOTS[r].titleKey)),
        files: slots.flatMap((slot) => filesFor(slot.role, tabData)),
        upstreamOnly: slots.length === 0 && edges.some((e) => e.to === s.step_id),
      });
    }
    return m;
  }, [steps, edges, slotsByStep, missingByStep, tabData, t]);
  // The datasets still to pick, once each: every slot of a role shares a file.
  const neededRoles = useMemo(
    () => new Set([...missingByStep.values()].flat()),
    [missingByStep],
  );

  // Steps a refused run pulses on the canvas. Cleared first, so a second
  // refusal restarts the animation.
  const [flashSteps, setFlashSteps] = useState<ReadonlySet<string>>(() => new Set());
  const flashTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const flash = useCallback((ids: string[]) => {
    if (flashTimer.current) clearTimeout(flashTimer.current);
    setFlashSteps(new Set());
    requestAnimationFrame(() => setFlashSteps(new Set(ids)));
    flashTimer.current = setTimeout(() => setFlashSteps(new Set()), 1800);
  }, []);
  useEffect(
    () => () => {
      if (flashTimer.current) clearTimeout(flashTimer.current);
    },
    [],
  );

  const handleRun = useCallback(
    async (scope: DagRunScope | null) => {
      if (!activeTabId) return;
      setRefusal(null);
      setWarnings(null);
      const showRefusedFiles = (src: RefusedFiles): boolean => {
        const bad = src.bad_files ?? [];
        if (bad.length === 0) return false;
        if (activeTabIdRef.current === activeTabId) {
          setRefusal({
            tabId: activeTabId, bad, ok: src.ok_files ?? [],
            resubmit: src.resubmit_without_bad_files === true,
          });
        }
        return true;
      };
      const idempotencyKey = newIdempotencyKey();
      if (steps.length === 0) {
        toast.error(t("workbench.noSteps"));
        return;
      }
      if (scope && !selectedStepId) return;
      if (tabSamples && !samplesState.version) {
        toast.error(samplesState.error ? st("samples.refLoadFailed", { error: samplesState.error }) : st("samples.stillLoading"));
        return;
      }
      // Refuse here, naming the step and what it lacks, rather than let the
      // submit fail downstream of the missing input.
      const lacking = stepsInScope(steps, edges, scope, selectedStepId).filter(
        (id) => (missingByStep.get(id) ?? []).length > 0,
      );
      if (lacking.length > 0) {
        const first = lacking[0];
        const tool = steps.find((s) => s.step_id === first)?.tool ?? first;
        const what = (missingByStep.get(first) ?? [])
          .map((r) => t(SLOTS[r].titleKey))
          .join(t("common.listSeparator"));
        const verbKey =
          SCOPES.find((s) => s.scope === scope)?.verbKey ?? "workbench.run";
        flash(lacking);
        toast.warning(
          t("workbench.cannotRun", {
            scope: t(verbKey),
            tool: resolveLabel(tool),
            what,
          }),
          {
          action: {
            label: t("workbench.goSelect"),
            onClick: () => {
              setInspectorTabId("overview");
              pushTab({ selection: [first] });
            },
          },
        });
        return;
      }
      // The backend reads the graph's manifest reference and exclusions from the stored
      // document, so what is stored must be what is on screen: wait for the write, and let
      // the check and the submission name that one version. A graph that could not be
      // stored is not run on the strength of an older copy.
      const stored = await saveNow();
      if (!stored.ok) {
        toast.error(st(stored.dropped ? "samples.saveConflictNoRun" : "samples.saveFailedNoRun"));
        return;
      }
      // Whatever the save path believes, what is stored is read again and compared with the screen;
      // the check and the submission name the version read here.
      const checked = await verifyStored(activeTabId);
      if (!checked.ok) {
        toast.error(st(checked.adopted ? "samples.storedDiffers" : "samples.saveFailedNoRun"));
        return;
      }
      const upstreamPinned = selectedStepId
        ? edges
            .filter((e) => e.to === selectedStepId)
            .flatMap(
              (e) =>
                steps.find((s) => s.step_id === e.from)?.pinned_run?.output_files ?? [],
            )
        : [];
      const request: SubmitDagBody = {
        thread_id: threadId ?? "",
        steps,
        edges,
        // The manifest's rows are the spectra; naming others as well is refused.
        raw_paths: tabSamples ? [] : tabRawPaths.filter((p) => !isFasta(p)),
        // The dataset bar's own field wins; a tab from before it existed still
        // carries its FASTA inside raw_paths, so that stays the fallback.
        fasta_path: fastaPath ?? tabRawPaths.find(isFasta) ?? null,
        ...(annotationPath ? { annotation_path: annotationPath } : {}),
        panel: activeTab?.panel ?? "bottom-up",
        tab_id: activeTabId,
        tab_version: checked.version,
        dataset_context: activeTab?.dataset_context ?? {},
        // A graph loaded from a template keeps its data requirements (PF-6).
        ...(activeTab?.template_id ? { template_id: activeTab.template_id } : {}),
        ...(scope && selectedStepId ? { target_step_id: selectedStepId, scope } : {}),
        // A pinned upstream run supplies this step's inputs, so the runner
        // uses that version's products instead of the newest ones.
        ...(scope && selectedStepId && upstreamPinned.length > 0
          ? { seed_overrides: { [selectedStepId]: upstreamPinned } }
          : {}),
      };

      const preflight = await preflightDag(request);
      const warned = preflight.warnings ?? [];
      if (warned.length > 0 && activeTabIdRef.current === activeTabId) {
        setWarnings({ tabId: activeTabId, items: warned });
      }
      if (!preflight.valid) {
        if (showRefusedFiles(preflight)) {
          // What the list does not already say still gets its message.
          const rest = uncoveredIssues(
            preflight.errors.map((e) => ({ code: e.code, detail: e.message.trim() })),
            preflight.bad_files ?? [],
          );
          if (rest.length > 0) {
            toast.error(
              t("workbench.preflightFailed", {
                errors: rest.map((i) => describeIssue(i.code, i.detail, wp)).join(t("common.semicolonSeparator")),
              }),
            );
          }
          return;
        }
        toast.error(
          t("workbench.preflightFailed", {
            errors: preflight.errors
              .map((e) => describeIssue(e.code, e.message, wp))
              .join(t("common.semicolonSeparator")),
          }),
        );
        return;
      }
      if (preflight.execution_plan.requires_confirmation) {
        const details = preflight.execution_plan.implicit_dependencies
          .map((d) => `${d.from} → ${d.to}：${d.reason}`)
          .join("\n");
        const confirmed = window.confirm(
          t("workbench.implicitDeps", { details }),
        );
        if (!confirmed) return;
      }

      // One key per click: if the request is sent again, the backend answers
      // with the run the first one started instead of starting another.
      // The graph may have been closed while the preflight was out (here, or in
      // another window): a closed graph is not run.
      if (!tabsRef.current.some((x) => x.tab_id === activeTabId)) {
        toast.error(lt("wbLife.submit.closed"));
        return;
      }
      let res: Awaited<ReturnType<typeof submitDag>>;
      try {
        res = await submitDag({ ...request, idempotency_key: idempotencyKey });
      } catch {
        // Resent with the same key and still no answer: the run may or may not
        // have started, and the user is told so rather than left guessing.
        toast.error(lt("wbLife.submit.noAnswer"));
        return;
      }
      if (!res.ok) {
        // The run table's own refusals are told by their code, in words of ours,
        // and a tab that already has a run gets the way out beside the refusal.
        const kind = refusalKind(res);
        if (kind === "RUN_ACTIVE") {
          const group = res.job_group_id;
          toast.error(lt("wbLife.submit.runActive"), {
            action: {
              label: lt("wbLife.submit.runActive.action"),
              onClick: () => void cancelRunsRef.current(group),
            },
          });
          return;
        }
        if (kind === "RUN_RECORD_FAILED") {
          toast.error(lt("wbLife.submit.recordFailed"));
          return;
        }
        if (kind === "STALE_TAB_VERSION") {
          toast.error(lt("wbLife.submit.staleTab"));
          return;
        }
        if (showRefusedFiles(res)) {
          const rest = uncoveredIssues(splitIssues(res.message), res.bad_files ?? []);
          if (rest.length > 0) {
            toast.error(
              t("workbench.submitFailed", {
                message: rest.map((i) => describeIssue(i.code, i.detail, wp)).join(t("common.semicolonSeparator")),
              }),
            );
          }
          return;
        }
        // The backend's own words — e.g. "上游尚无已完成产物，无法续跑" — rather
        // than a message of our own that would hide what it actually refused.
        toast.error(t("workbench.submitFailed", { message: describeRefusal(res.message, wp) }));
        return;
      }
      pushTab({
        runs: [
          ...(activeTab?.runs ?? []),
          {
            job_group_id: res.pre_ref.job_group_id,
            submitted_at: new Date().toISOString(),
          },
        ],
      });
      toast.success(
        t("workbench.submitted", {
          count: steps.length,
          id: res.pre_ref.job_group_id,
        }),
      );
    },
    [
      activeTabId, activeTab, steps, edges, tabRawPaths, threadId,
      selectedStepId, pushTab, fastaPath, annotationPath,
      missingByStep, flash, resolveLabel, t, wp, lt, st, tabSamples, samplesState.version, samplesState.error, saveNow, verifyStored,
    ],
  );

  // ── Pinned versions ──────────────────────────────────────────────────────
  // The 对比 page joins the inspector's sections while two or more graphs are
  // ticked. With no step selected it is the only page, and the drawer shows only
  // when it was asked for.
  const shellPlugin = useMemo<PanelPlugin>(
    () =>
      comparing
        ? {
            ...plugin,
            inspectorTabs: [
              ...(selectedStepId ? plugin.inspectorTabs : []),
              { id: "compare", label: cmpT("compare.tab"), render: NULL_TAB },
            ],
          }
        : plugin,
    [plugin, comparing, selectedStepId, cmpT],
  );
  const shellTabId = comparing
    ? !selectedStepId && inspectorTabId !== "compare" ? null : inspectorTabId
    : selectedStepId ? (inspectorTabId === "compare" ? "overview" : inspectorTabId) : null;
  const pinnedSteps = useMemo(
    () => new Set(steps.filter((s) => s.pinned_run).map((s) => s.step_id)),
    [steps],
  );
  // A step whose tool was switched off in settings stays on the canvas,
  // flagged and read-only; the backend refuses to run it.
  const disabledSteps = useMemo(
    () =>
      new Set(
        steps
          .filter((s) => registry.byName[s.tool]?.enabled === false)
          .map((s) => s.step_id),
      ),
    [steps, registry.byName],
  );

  const handlePin = useCallback(
    (run: StepRun | null) => {
      if (!selectedStepId) return;
      pushTab({
        steps: steps.map((s) => {
          if (s.step_id !== selectedStepId) return s;
          if (!run) {
            const { pinned_run: _unpinned, ...rest } = s;
            return rest;
          }
          return {
            ...s,
            pinned_run: { node_id: run.node_id, output_files: run.output_files },
          };
        }),
      });
    },
    [selectedStepId, steps, pushTab],
  );

  const updateParams = useCallback(
    (params: Record<string, unknown>, editedKeys: readonly string[] = []) => {
      if (!selectedStepId) return;
      if (activeTabId) markEdited(activeTabId, selectedStepId, editedKeys);
      pushTab({
        steps: steps.map((s) =>
          s.step_id === selectedStepId ? { ...s, params } : s,
        ),
      });
    },
    [selectedStepId, steps, pushTab, activeTabId, markEdited],
  );

  // ── Stop a run ───────────────────────────────────────────────────────────
  // Until now the header offered 运行 / 范围 / 全屏 and no way back: once a run
  // was under way the only exit was POST /nodes/{id}/cancel by hand. The nodes
  // a stop applies to are the ones this tab has in flight — the same rows the
  // canvas is already polling.
  const liveNodeIds = useMemo(() => liveNodeIdsOf(rawByStep), [rawByStep]);
  const [stopping, setStopping] = useState(false);
  // A run is going while some step is, or while the run table says it has begun and no
  // step has a node yet (QUEUED); one already being cancelled is not offered again.
  const runOpen =
    tabRun?.state === "QUEUED" || tabRun?.state === "RUNNING" || tabRun?.state === "NEEDS_DECISION";
  // Cancel this tab's unfinished runs. `known` is the run a refusal named; without it
  // the run history is asked. One cancel at a time: a second click or toast action
  // while one is out is dropped.
  const cancelling = useRef(false);
  const cancelActiveRuns = useCallback(async (known?: string) => {
    if (cancelling.current) return;
    cancelling.current = true;
    setStopping(true);
    // One budget for everything below, the run-history lookup included: the
    // button never stays on 正在停止 past it.
    const deadline = Date.now() + CANCEL_TIMEOUT_MS;
    const seconds = Math.round(CANCEL_TIMEOUT_MS / 1000);
    try {
      // The runs of this tab still going: asked of the run history, which holds
      // the agent's runs as well as the ones started from here.
      let groups: string[] = known ? [known] : [];
      let lookupTimedOut = false;
      if (!known) {
        const ctl = new AbortController();
        const timer = setTimeout(() => ctl.abort(), Math.min(RUN_LOOKUP_TIMEOUT_MS, CANCEL_TIMEOUT_MS));
        try {
          const qs = new URLSearchParams({
            thread_id: threadId ?? "",
            tab_id: activeTabId ?? "",
            panel: activeTab?.panel ?? "bottom-up",
          });
          const r = await fetch(`/api/dag-tab-runs?${qs}`, { cache: "no-store", signal: ctl.signal });
          if (r.ok) {
            const body = (await r.json()) as {
              runs?: { job_group_id?: string | null; finished_at?: string | null }[];
            };
            groups = unfinishedGroups(body.runs ?? []);
          }
        } catch {
          lookupTimedOut = ctl.signal.aborted;
          // Fall back on the tab's own record of the runs it submitted.
        } finally {
          clearTimeout(timer);
        }
      }
      if (groups.length === 0 && runOpen && tabRun) groups = [tabRun.job_group_id];
      if (groups.length === 0) {
        const last = activeTab?.runs?.[activeTab.runs.length - 1]?.job_group_id;
        if (last) groups = [last];
      }
      if (groups.length === 0) {
        toast.error(
          lookupTimedOut ? lt("wbLife.cancel.timeout", { seconds }) : lt("wbLife.cancel.noRun"),
        );
        return;
      }
      const reason = t("workbench.stopReason");
      const left = Math.max(1000, deadline - Date.now());
      const outcomes = await Promise.all(groups.map((g) => cancelRunGroup(g, reason, left)));
      const done = outcomes.filter(
        (o): o is Extract<CancelRunOutcome, { kind: "cancelled" }> => o.kind === "cancelled",
      );
      const count = done.reduce((n, o) => n + o.nodesCancelled, 0);
      const bad = outcomes.filter((o) => o.kind !== "cancelled");
      const why = (o: CancelRunOutcome) =>
        o.kind === "notFound"
          ? lt("wbLife.cancel.r.notFound")
          : o.kind === "timeout"
            ? lt("wbLife.cancel.r.timeout", { seconds })
            : o.kind === "foreignOwner"
              ? lt("wbLife.cancel.r.foreignOwner")
              : o.kind === "failed"
                ? o.status === null ? lt("wbLife.cancel.network") : `HTTP ${o.status}`
                : "";
      if (bad.length === 0) {
        toast.success(
          count > 0 ? lt("wbLife.cancel.done", { count }) : lt("wbLife.cancel.doneNone"),
        );
      } else if (done.length > 0) {
        // Some runs stopped and some did not: never reported as a success.
        toast.error(
          lt("wbLife.cancel.partial", {
            ok: done.length,
            count,
            fail: bad.length,
            reasons: [...new Set(bad.map(why))].join(t("common.semicolonSeparator")),
          }),
        );
      } else {
        const failed = bad.find((o) => o.kind === "failed");
        if (bad.every((o) => o.kind === "foreignOwner")) {
          // Recorded, not stopped: neither a success nor a failure of the request.
          toast.warning(lt("wbLife.cancel.foreignOwner"));
        } else if (bad.some((o) => o.kind === "timeout")) {
          toast.error(lt("wbLife.cancel.timeout", { seconds }));
        } else if (failed && failed.kind === "failed") {
          toast.error(lt("wbLife.cancel.failed", { detail: why(failed) }));
        } else {
          toast.error(lt("wbLife.cancel.notFound"));
        }
      }
    } finally {
      cancelling.current = false;
      setStopping(false);
    }
  }, [runOpen, tabRun, t, lt, threadId, activeTabId, activeTab]);
  cancelRunsRef.current = cancelActiveRuns;

  const handleStop = useCallback(async () => {
    if (liveNodeIds.length === 0 && !runOpen) return;
    const { running, queued } = liveSplitOf(rawByStep);
    const ask = queued > 0
      ? lt("wbLife.stop.confirmSplit", { running, queued })
      : running > 0
        ? t("workbench.stopConfirm", { count: running })
        : lt("wbLife.stop.confirmRun");
    if (!window.confirm(ask)) return;
    await cancelActiveRuns();
  }, [liveNodeIds, runOpen, rawByStep, cancelActiveRuns, t, lt]);

  // ── Stale steps ──────────────────────────────────────────────────────────
  // What a step would run with now, against what its last run actually used.
  // /dag-tab-status carries the resolved inputs but not the params, so the
  // params come from the nodes endpoint, keyed by the ids it just reported.
  const statusNodeIds = useMemo(
    () =>
      [...rawByStep.values()]
        .map((n) => n.node_id)
        .filter(Boolean)
        .sort()
        .join(","),
    [rawByStep],
  );
  // Asked again when a node changes status too, so a run that has just
  // finished gets its finish time (the inspector head shows it).
  const statusKey = useMemo(
    () =>
      [...rawByStep.values()]
        .filter((n) => n.node_id)
        .map((n) => `${n.node_id}:${n.status}`)
        .sort()
        .join(","),
    [rawByStep],
  );
  const [runTimes, setRunTimes] = useState<Record<string, RunTimes>>({});
  useEffect(() => {
    if (!statusNodeIds) {
      setRunTimes({});
      return;
    }
    let cancelled = false;
    void (async () => {
      try {
        const r = await fetch(
          `/api/nodes?node_ids=${encodeURIComponent(statusNodeIds)}`,
          { cache: "no-store" },
        );
        if (!r.ok) return;
        const body = (await r.json()) as {
          nodes?: Array<{ node_id: string } & RunTimes>;
        };
        if (cancelled) return;
        setRunTimes(
          Object.fromEntries(
            (body.nodes ?? []).map((n) => [
              n.node_id,
              {
                submitted_at: n.submitted_at ?? null,
                started_at: n.started_at ?? null,
                finished_at: n.finished_at ?? null,
              },
            ]),
          ),
        );
      } catch {
        /* offline — no badges rather than wrong ones */
      }
    })();
    return () => {
      cancelled = true;
    };
    // statusKey covers statusNodeIds and also changes with each status.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [statusKey]);

  // ── Fork ─────────────────────────────────────────────────────────────────
  const handleFork = useCallback(() => {
    if (!selectedStepId) return;
    const forked = forkStep(steps, edges, selectedStepId);
    if (!forked) return;
    const anchor = positions[selectedStepId] ?? { x: 0, y: 0 };
    pushTab({
      steps: forked.steps,
      edges: forked.edges,
      selection: [forked.newStepId],
      positions: {
        ...positions,
        [forked.newStepId]: { x: anchor.x, y: anchor.y + NODE_H + 60 },
      },
    });
  }, [selectedStepId, steps, edges, positions, pushTab]);

  // ── Auto-layout ──────────────────────────────────────────────────────────
  // Lays the DAG out left-to-right by layer. Applied to the graph imperatively
  // (immediate: it re-routes the edges and fits the view) AND persisted, so
  // the arrangement survives a reload. Without this the canvas's Reset-layout
  // button called `onResetLayout?.()` with nothing behind it.
  const handleResetLayout = useCallback(() => {
    if (steps.length === 0) return;
    const pos = elkLayout(steps, edges);
    canvasRef.current?.applyPositions(pos);
    pushTab({ positions: pos });
  }, [steps, edges, pushTab]);

  // A tab built on the server — a template or workflow the agent assembled —
  // can arrive with steps that have no position; the canvas would stack them
  // all on the origin. Lay the tab out and save it, as Reset layout does, once
  // per set of unplaced steps (a failed save does not retry in a loop). The
  // whole graph is laid out, not only the unplaced steps, so none overlap.
  const autoLaidOutRef = useRef<string | null>(null);
  useEffect(() => {
    if (loading || !activeTabId || steps.length === 0) return;
    const unplaced = steps.filter((s) => !positions[s.step_id]).map((s) => s.step_id);
    if (unplaced.length === 0) return;
    const key = `${activeTabId}:${unplaced.join(",")}`;
    if (autoLaidOutRef.current === key) return;
    autoLaidOutRef.current = key;
    handleResetLayout();
  }, [loading, activeTabId, steps, positions, handleResetLayout]);

  // ── Templates ────────────────────────────────────────────────────────────
  // A template fills the active tab when that tab has no steps yet, and opens
  // in a new tab otherwise; either way the tab takes the template's name. Its
  // steps and edges are written to the graph document as the template has
  // them, laid out left to right. The datasets it reads are not filled in:
  // they are still picked on each step's 输入 tab.
  const activeTabRef = useRef(activeTab);
  useEffect(() => {
    activeTabRef.current = activeTab;
  }, [activeTab]);
  // Frame the loaded graph once the canvas has drawn its nodes.
  const [fitTick, setFitTick] = useState(0);
  useEffect(() => {
    if (fitTick === 0) return;
    const id = setTimeout(() => canvasRef.current?.fit(), 120);
    return () => clearTimeout(id);
  }, [fitTick]);

  const loadTemplate = useCallback(
    async (templateId: string, scope?: string) => {
      let detail: TemplateDetail;
      try {
        const q = [threadId && `thread_id=${encodeURIComponent(threadId)}`, scope && `scope=${scope}`].filter(Boolean);
        const r = await fetch(`/api/templates/${encodeURIComponent(templateId)}${q.length ? `?${q.join("&")}` : ""}`, {
          cache: "no-store",
        });
        if (r.status === 409) {
          // The backend refuses a template whose tools cannot run here.
          const refusal = (await r.json().catch(() => ({}))) as { detail?: unknown };
          toast.error(
            wp("wbPal.tpl.refused", {
              label: templateId,
              detail: typeof refusal.detail === "string" ? refusal.detail : "HTTP 409",
            }),
          );
          return;
        }
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        detail = (await r.json()) as TemplateDetail;
      } catch (err) {
        toast.error(
          t("workbench.templateLoadFailed", {
            error: err instanceof Error ? err.message : String(err),
          }),
        );
        return;
      }
      const title = detail.label?.trim() || templateId;
      const content: Partial<GraphTab> = {
        title,
        template_id: templateId,
        // Written even when absent, so an earlier template's requirements do
        // not linger on a reused tab.
        data_requirements: detail.data_requirements,
        steps: detail.steps,
        edges: detail.edges,
        positions: elkLayout(detail.steps, detail.edges),
        selection: [],
      };
      const current = activeTabRef.current;
      if (current && current.steps.length === 0) patchTab(current.tab_id, content);
      else addTab(content);
      setFitTick((n) => n + 1);
      toast.success(
        t("workbench.templateLoaded", {
          title,
          count: detail.steps.length,
        }),
      );
    },
    [patchTab, addTab, t, wp, threadId],
  );
  // Saving needs every step run to completion; name the first one that has not.
  const unfinishedStep = steps.find((s) => nodeByStep.get(s.step_id)?.status !== "COMPLETED")?.step_id;

  // ── Run menu ─────────────────────────────────────────────────────────────
  // Opens on the arrow, focuses its first enabled entry, and closes on Esc
  // (focus back on the arrow), on a click outside, or once a scope is chosen.
  const [runMenuOpen, setRunMenuOpen] = useState(false);
  const runRef = useRef<HTMLDivElement | null>(null);
  const runMoreRef = useRef<HTMLButtonElement | null>(null);
  useEffect(() => {
    if (!runMenuOpen) return;
    runRef.current
      ?.querySelector<HTMLButtonElement>('[role="menuitem"]:not(:disabled)')
      ?.focus();
    const onDown = (e: MouseEvent) => {
      if (!runRef.current?.contains(e.target as Node)) setRunMenuOpen(false);
    };
    document.addEventListener("mousedown", onDown);
    return () => document.removeEventListener("mousedown", onDown);
  }, [runMenuOpen]);
  const onRunMenuKey = (e: React.KeyboardEvent) => {
    if (!runMenuOpen) return;
    if (e.key === "Escape") {
      // Not also leaving fullscreen: that listener sits on window.
      e.stopPropagation();
      setRunMenuOpen(false);
      runMoreRef.current?.focus();
      return;
    }
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    e.preventDefault();
    const items = [
      ...(runRef.current?.querySelectorAll<HTMLButtonElement>(
        '[role="menuitem"]:not(:disabled)',
      ) ?? []),
    ];
    if (items.length === 0) return;
    const at = items.indexOf(document.activeElement as HTMLButtonElement);
    const next =
      e.key === "ArrowDown" ? (at + 1) % items.length : at <= 0 ? items.length - 1 : at - 1;
    items[next].focus();
  };

  const stepIds = useMemo(() => steps.map((s) => s.step_id), [steps]);

  // ── Empty canvas ─────────────────────────────────────────────────────────
  // Its two ways to start both live in the tool rail: open the rail (it may
  // have been collapsed) on the right tab, and for 添加第一个工具 put the cursor
  // in the tool search once that tab has rendered.
  const [railCollapsed, setRailCollapsed] = useState(false);
  const [searchFocusTick, setSearchFocusTick] = useState(0);
  useEffect(() => {
    if (searchFocusTick === 0) return;
    document.querySelector<HTMLInputElement>('[data-testid="wb-tool-search"]')?.focus();
  }, [searchFocusTick]);
  // No open graph at all (every one closed, or a document with none) is not the
  // same as an empty graph: say what happened and how to get a graph back.
  const noOpenGraph = !loading && !loadError && doc !== null && tabs.length === 0;
  // Work done outside the workbench: no graph has steps, yet AutoSearch runs or outputs exist.
  const allGraphsEmpty = !loading && !loadError && doc !== null && !tabs.some((x) => (x.steps ?? []).length > 0);
  const outcomes = useThreadOutcomes(threadId, allGraphsEmpty && Boolean(onOpenDock));
  const emptyCanvas = !loading && !loadError && !noOpenGraph && onOpenDock && showOutcomes(tabs, outcomes) ? (
    <OutcomesEmpty
      outcomes={outcomes}
      closedCount={closedTabs.length}
      onOpenAutoSearch={(runId) => onOpenDock("research", runId ? { run: runId } : undefined)}
      onOpenOutputs={() => onOpenDock("artifacts")}
      onNew={() => addTab()}
      onShowClosed={() => setClosedOpen(true)}
    />
  ) : !loading && !loadError && noOpenGraph ? (
    <NoOpenGraph
      closedCount={closedTabs.length}
      onNew={() => addTab()}
      onShowClosed={() => setClosedOpen(true)}
    />
  ) : !loading && !loadError && steps.length === 0 && (
    <CanvasEmpty
      onBrowseTemplates={() => {
        setRailCollapsed(false);
        setRailTab("templates");
      }}
      onAddTool={() => {
        setRailCollapsed(false);
        setRailTab("tools");
        setSearchFocusTick((n) => n + 1);
      }}
    />
  );

  const header = (
    <>
    <div className="pipeline-header">
      <div className="pipeline-header__left">
        <GraphSwitcher
          tabs={tabs}
          activeTabId={activeTabId}
          recent={recent}
          stateOf={tabStateOf}
          detailOf={tabDetailOf}
          familyOf={(id) => tabBadge(tabs.find((x) => x.tab_id === id)?.steps ?? [], registry.byName)}
          open={switcherOpen}
          onOpenChange={setSwitcherOpen}
          onSelect={setActiveTabId}
          onAdd={() => addTab()}
          onClose={closeGraph}
          onRename={renameTab}
          compare={threadId ? {
            selected: compareSel?.kind === "tabs" ? compareSel.tabIds : [],
            max: COMPARE_MAX,
            onToggle: (id) => setCompareSel((prev) => toggleCompareTab(prev, id, tabs)),
            onOpen: openCompare,
            onClear: closeCompare,
            onOpenWithBase: (id) => {
              const tab = tabs.find((x) => x.tab_id === id);
              const sel = tab ? compareWithBase(tab, tabs) : null;
              if (!sel) return;
              setCompareSel(sel);
              openCompare();
            },
          } : undefined}
        />
        {chosenSteps.length > 0 && (
          <div className="wb-nodecmp" data-testid="wb-node-compare-bar" role="group" aria-label={cmpT("compare.nodes.title")}>
            <span>{cmpT("compare.nodes.chosen", { count: chosenSteps.length })}</span>
            <button
              type="button"
              className="wb-ghost"
              data-testid="wb-node-compare-open"
              disabled={!nodeCmp.ok}
              title={nodeCmp.ok ? undefined : cmpT(`compare.nodes.block.${nodeCmp.block}`)}
              onClick={() => {
                if (!nodeCmp.ok) return;
                setCompareSel(nodeCmp.sel);
                openCompare();
              }}
            >
              {cmpT("compare.nodes.open")}
            </button>
            <button
              type="button"
              className="wb-ghost"
              data-testid="wb-node-compare-clear"
              onClick={() => {
                setChosenSteps([]);
                setChosenFull(false);
                if (compareSel?.kind === "nodes") closeCompare();
              }}
            >
              {cmpT("compare.clear")}
            </button>
            {chosenFull && (
              <span className="wb-nodecmp__why" data-testid="wb-node-compare-max">{cmpT("compare.nodes.max")}</span>
            )}
            {!nodeCmp.ok && nodeCmp.block !== "needTwo" && (
              <span className="wb-nodecmp__why" data-testid="wb-node-compare-why">
                {cmpT(`compare.nodes.block.${nodeCmp.block}`)}
              </span>
            )}
          </div>
        )}
      </div>
      <div className="wb-head-actions">
        <button
          type="button"
          className="wb-ghost"
          data-testid="wb-samples-open"
          title={tabSamples ? st("samples.openWith", { name: samplesState.version?.name ?? "", version: tabSamples.version }) : st("samples.open")}
          onClick={() => setSamplesOpen(true)}
        >
          {st("samples.open")}
          {tabSamples && <span data-testid="wb-samples-badge"> · v{tabSamples.version}</span>}
        </button>
        <div className="wb-run" ref={runRef} onKeyDown={onRunMenuKey}>
          <button
            type="button"
            className="wb-run__main"
            aria-label={t("workbench.scope.all")}
            title={t("workbench.runAllTitle")}
            disabled={steps.length === 0}
            onClick={() => {
              setRunMenuOpen(false);
              void handleRun(null);
            }}
          >
            <Play size={11} fill="currentColor" aria-hidden />
            {t("workbench.run")}
          </button>
          <button
            ref={runMoreRef}
            type="button"
            className="wb-run__more"
            aria-label={t("workbench.chooseScope")}
            aria-haspopup="menu"
            aria-expanded={runMenuOpen}
            aria-controls={RUN_MENU_ID}
            disabled={steps.length === 0}
            onClick={() => setRunMenuOpen((v) => !v)}
          >
            <ChevronDown size={13} strokeWidth={1.6} aria-hidden />
          </button>
          {runMenuOpen && (
            <div id={RUN_MENU_ID} role="menu" aria-label={t("workbench.runScope")} className="wb-run-menu">
              <div className="wb-run-menu__ctx">
                {selectedStep ? (
                  <>
                    {t("workbench.currentStep")}
                    <b>{resolveLabel(selectedStep.tool)}</b>
                  </>
                ) : (
                  t("workbench.selectStepFirst")
                )}
              </div>
              {SCOPES.map(({ labelKey, scope, descKey, Icon }) => {
                const needsStep = scope !== null && !selectedStepId;
                const label = t(labelKey);
                const desc = t(descKey);
                return (
                  <React.Fragment key={labelKey}>
                    <button
                      type="button"
                      role="menuitem"
                      className="wb-run-menu__item"
                      aria-label={label}
                      title={needsStep ? t("workbench.selectStepFirstShort") : desc}
                      disabled={needsStep}
                      onClick={() => {
                        setRunMenuOpen(false);
                        void handleRun(scope);
                      }}
                    >
                      <Icon size={14} strokeWidth={1.6} aria-hidden />
                      <span className="wb-run-menu__t">{label}</span>
                      <span className="wb-run-menu__d">{desc}</span>
                    </button>
                    {scope === null && <div className="wb-run-menu__sep" role="separator" />}
                  </React.Fragment>
                );
              })}
            </div>
          )}
        </div>
        {(liveNodeIds.length > 0 || runOpen) && (
          <button
            type="button"
            className="wb-stop"
            data-testid="wb-stop"
            title={t("workbench.stopTitle")}
            aria-label={t("workbench.stop")}
            disabled={stopping}
            onClick={() => void handleStop()}
          >
            <Square size={11} fill="currentColor" aria-hidden />
            {t("workbench.stop")}
          </button>
        )}
        <button
          type="button"
          className="wb-icon-btn"
          // 锚点不跟着界面语言走：aria-label 入典之后，e2e 认 testid 与 data-state
          // （fe-i18n 报告 §3.1 的同一条教训）。
          data-testid="wb-fullscreen"
          data-state={fullscreen ? "on" : "off"}
          title={fullscreen ? t("workbench.exitFullscreen") : t("workbench.fullscreen")}
          aria-label={
            fullscreen ? t("workbench.exitFullscreen") : t("workbench.enterFullscreen")
          }
          onClick={() => setFullscreen((v) => !v)}
        >
          {fullscreen ? <Minimize2 size={15} strokeWidth={1.6} /> : <Maximize2 size={15} strokeWidth={1.6} />}
        </button>
        {onClose && (
          <button
            type="button"
            className="wb-icon-btn"
            data-testid="wb-close"
            title={t("dock.close")}
            aria-label={t("dock.close")}
            onClick={onClose}
          >
            <X size={15} strokeWidth={1.6} aria-hidden />
          </button>
        )}
      </div>
      {/* Row 2, the graph's status line: its size, whether its data is all
          chosen, and — once it has run — where each step stands. Off row 1 so
          the name and the run controls keep one line on a narrow dock. */}
      <div className="wb-status-row">
        <span className="pipeline-header__subtitle">
          {loading
            ? t("workbench.loadingDraft")
            : t("workbench.graphSize", { steps: steps.length, edges: edges.length })}
        </span>
        {steps.length > 0 && (
          <span
            className={"wb-pill " + (neededRoles.size > 0 ? "wb-pill--need" : "wb-pill--ready")}
            data-testid="wb-readiness"
          >
            {neededRoles.size > 0
              ? t("workbench.missingData", { count: neededRoles.size })
              : t("workbench.dataReady")}
          </span>
        )}
        <ClosedGraphsButton
          count={closedTabs.length}
          open={closedOpen}
          onToggle={() => setClosedOpen((v) => !v)}
        />
        <RunOverview
          stepIds={stepIds}
          statusByStep={nodeByStep}
          selectedStepId={selectedStepId}
          onLocate={(id) => pushTab({ selection: [id] })}
        />
      </div>
      <SyncNotices
        statusStale={statusStale}
        loadError={loadError}
        saveError={saveError}
        readStale={readStale}
        onRetryLoad={() => void retryLoad()}
        onRetrySave={() => void retrySave()}
      />
      {tabRun?.state === "NEEDS_DECISION" && threadId && activeTab && (
        <DecisionPanel
          key={`${tabRun.job_group_id}:${tabRun.decision?.pass ?? 1}`}
          threadId={threadId}
          tabId={activeTab.tab_id}
          panel={activeTab.panel}
          jobGroupId={tabRun.job_group_id}
          exclusion={exclusionDeps}
          onRemedy={setRemedy}
          labelOf={(stepId) => {
            const tool = steps.find((s) => s.step_id === stepId)?.tool;
            return tool ? resolveLabel(tool) : stepId;
          }}
        />
      )}
      {threadId && activeTab && remedies[activeTab.tab_id] && (
        <ExclusionRemedy
          key={activeTab.tab_id}
          info={remedies[activeTab.tab_id]}
          deps={{ threadId, tabId: activeTab.tab_id, panel: activeTab.panel, ...exclusionDeps }}
          onDone={() => setRemedy(activeTab.tab_id, null)}
        />
      )}
      {refusal && refusal.tabId === activeTabId && (
        <RefusalFiles
          bad={refusal.bad}
          ok={refusal.ok}
          resubmit={refusal.resubmit}
          onDismiss={() => setRefusal(null)}
        />
      )}
      {warnings && warnings.tabId === activeTabId && (
        <PreflightWarnings warnings={warnings.items} onDismiss={() => setWarnings(null)} />
      )}
      {agentNotice && agentNotice.tabId !== activeTabId && tabs.some((x) => x.tab_id === agentNotice.tabId) && (
        <AgentTabNotice
          title={agentNotice.title}
          onSwitch={() => {
            setActiveTabId(agentNotice.tabId);
            dismissAgentNotice();
          }}
          onDismiss={dismissAgentNotice}
        />
      )}
      {closedOpen && (
        <ClosedGraphsList
          tabs={closedTabs}
          onReopen={(id, panel) => reopenTab(id, true, panel)}
          onHide={() => setClosedOpen(false)}
        />
      )}
      <TabBar
        tabs={quickTabs}
        activeTabId={activeTabId}
        onSelect={setActiveTabId}
        onAdd={() => addTab()}
        onClose={closeGraph}
        onRename={renameTab}
        stateOf={tabStateOf}
        detailOf={tabDetailOf}
        moreCount={tabs.length - quickTabs.length}
        onMore={() => setSwitcherOpen((v) => !v)}
        moreExpanded={switcherOpen}
        ariaLabel={t("workbench.canvasTabs")}
      />
    </div>
    </>
  );

  // The inspector's head: which step, its state and last run, the one line
  // that matters most about it, and the actions on the whole step.
  const [inspectorMax, setInspectorMax] = useState(false);
  const [inspectorH, setInspectorH] = useState(INSPECTOR_DEFAULT_H);
  useEffect(() => setInspectorH(readInspectorHeight()), []);
  const resizeInspector = useCallback((h: number) => {
    setInspectorH(h);
    try {
      window.localStorage.setItem(INSPECTOR_H_KEY, String(h));
    } catch {
      /* storage off — the height lasts for this page only */
    }
  }, []);
  // What the drawer really covers (the CSS caps it on a short canvas); before
  // it is measured, the height asked for.
  const [inspectorMeasured, setInspectorMeasured] = useState(0);
  const selectedTool = selectedStep ? registry.byName[selectedStep.tool] : undefined;
  const selectedUnavailable =
    selectedTool?.available === false
      ? selectedTool.unavailable_reason ?? t("workbench.toolUnavailable")
      : null;
  const selectedDisabled = selectedTool?.enabled === false;
  const selectedMissing = selectedStepId ? missingByStep.get(selectedStepId) ?? [] : [];
  const selectedStatus = selectedRun?.status ?? null;
  const inspectorHead = selectedStep ? (
    <>
    <NodeSummary
      title={resolveLabel(selectedStep.tool)}
      family={familyLabel(resolveFamily(selectedStep.tool))}
      status={displayStatus(selectedStatus, selectedRun?.queued)}
      shards={selectedRun?.shards ?? null}
      times={pinnedNodeId ? selectedPinnedSource?.times ?? null : selectedNodeId ? runTimes[selectedNodeId] ?? null : null}
      verdict={pickVerdict({
        status: selectedStatus,
        disabled: selectedDisabled,
        unavailable: selectedUnavailable,
        errorMessage: selectedRun?.error_message ?? null,
        needs:
          selectedMissing.length > 0
            ? selectedMissing.map((r) => t(SLOTS[r].titleKey)).join(t("common.listSeparator"))
            : null,
        outputCount: selectedRun?.output_files.length ?? 0,
      })}
      pinned={pinnedSteps.has(selectedStep.step_id)}
      disabled={selectedDisabled}
      needsData={selectedMissing.length > 0}
      canRun={
        !selectedDisabled &&
        !selectedUnavailable &&
        !(selectedStatus && LIVE_RUN_STATUSES.has(selectedStatus))
      }
      maximized={inspectorMax}
      onRun={() => void handleRun("single")}
      onFork={handleFork}
      onToggleMaximize={() => setInspectorMax((v) => !v)}
      onClose={() => pushTab({ selection: [] })}
      onGo={setInspectorTabId}
    />
    <div className="wb-nodecmp-add">
      <button type="button" className="wb-ghost" data-testid="wb-node-compare-toggle"
        onClick={() => toggleChosen(selectedStep.step_id)}>
        {cmpT(chosenSet.has(selectedStep.step_id) ? "compare.nodes.remove" : "compare.nodes.add")}
      </button>
      <span data-testid="wb-node-compare-help">{cmpT("compare.nodes.help")}</span>
    </div>
    </>
  ) : null;

  const palette = (
    <>
      <div className="wb-rail-tabs" role="group" aria-label={t("workbench.railAria")}>
        {RAIL_TABS.map((tab) => (
          <button
            key={tab.id}
            type="button"
            aria-pressed={railTab === tab.id}
            onClick={() => setRailTab(tab.id)}
            className={"wb-rail-tab" + (railTab === tab.id ? " wb-rail-tab--active" : "")}
          >
            {t(tab.labelKey)}
          </button>
        ))}
      </div>
      {railTab === "templates" ? (
        <TemplateGallery
          onLoad={loadTemplate}
          threadId={threadId ?? null}
          tabId={activeTabId}
          stepCount={steps.length}
          saveBlockedReason={unfinishedStep ? wp("wbPal.tpl.stepNotDone", { step: unfinishedStep }) : null}
          toolLabel={resolveLabel}
        />
      ) : (
        <>
          <div className="bu-palette__tabs wb-filter" role="group" aria-label={t("workbench.familyFilter")}>
            {FILTERS.map((f) => (
              <button
                key={f.id}
                type="button"
                aria-pressed={filter === f.id}
                title={wp(f.hintKey)}
                onClick={() => setFilter(f.id)}
                className={"bu-palette__tab" + (filter === f.id ? " bu-palette__tab--active" : "")}
              >
                {t(f.labelKey)}
              </button>
            ))}
          </div>
          <div className="px-2 pt-2">
            <input
              type="search"
              value={toolQuery}
              onChange={(e) => setToolQuery(e.target.value)}
              placeholder={t("workbench.searchTools")}
              aria-label={t("workbench.searchTools")}
              data-testid="wb-tool-search"
              autoComplete="off"
              className="h-8 w-full rounded-md border border-line bg-background px-2.5 text-[13px] text-foreground outline-none placeholder:text-fg-subtle focus:border-line-strong focus-visible:ring-2 focus-visible:ring-ring/40"
            />
            <div className="wb-pal-hint">{wp("wbPal.hint")}</div>
          </div>
          {registry.tools.length === 0 ? (
            registry.error ? (
              <div className="wb-pal-state" role="alert" data-testid="wb-tools-error">
                <CircleAlert size={18} strokeWidth={1.6} className="wb-pal-state__icon" aria-hidden />
                <div className="wb-pal-state__title">
                  {registry.errorStatus === 503 ? wp("wbPal.tools.notReady") : wp("wbPal.loadFailed")}
                </div>
                <div className="wb-pal-state__reason">
                  {registry.errorStatus === 503 ? wp("wbPal.tools.notReadyHint") : registry.error}
                </div>
                <button
                  type="button"
                  className="wb-ghost"
                  disabled={registry.loading}
                  onClick={() => void registry.refresh()}
                >
                  <RotateCw size={13} strokeWidth={1.6} aria-hidden />
                  {registry.loading ? wp("wbPal.retrying") : wp("wbPal.retry")}
                </button>
              </div>
            ) : registry.loading || registry.rev === null ? (
              <div className="wb-pal-skeleton" role="status" aria-label={t("tools.loading")} data-testid="wb-tools-loading">
                {[4, 3, 3].map((rows, g) => (
                  <div key={g} className="wb-pal-skeleton__group" aria-hidden>
                    <div className="wb-skel wb-skel--head" />
                    {Array.from({ length: rows }, (_, i) => (
                      <div key={i} className="wb-skel wb-skel--row" style={{ width: `${78 - ((i * 17 + g * 11) % 34)}%` }} />
                    ))}
                  </div>
                ))}
              </div>
            ) : (
              <div className="bu-tpl-empty">{wp("wbPal.noTools")}</div>
            )
          ) : (
            <>
              {plugin.palette.tools.length === 0 && (
                <div className="bu-tpl-empty">
                  {toolQuery.trim() ? (
                    <>
                      {t("workbench.noToolMatch")}
                      <button type="button" className="wb-ghost wb-pal-clear" onClick={() => setToolQuery("")}>
                        {wp("wbPal.clearSearch")}
                      </button>
                    </>
                  ) : (
                    wp("wbPal.emptyFilter")
                  )}
                </div>
              )}
              <Palette
                plugin={plugin}
                familyOrder={paletteOrder(plugin.palette.tools)}
                searching={!!toolQuery.trim()}
                onAddTool={(id) => addTool(id)}
              />
            </>
          )}
        </>
      )}
    </>
  );

  return (
    <BasePanel
      plugin={shellPlugin}
      className={fullscreen ? "bu-shell--fullscreen" : undefined}
      header={header}
      palette={palette}
      // The tool rail sits on the right, beside the canvas. The inspector shows
      // only while a step is selected, as a drawer over the canvas's bottom
      // edge (left of the rail); the canvas keeps the graph clear of it.
      palettePosition="right"
      paletteCollapsed={railCollapsed}
      onPaletteCollapsedChange={setRailCollapsed}
      inspectorOverlay
      inspectorHead={inspectorHead}
      inspectorTabsLabel={nd("nd.sectionsAria")}
      inspectorHeight={inspectorH}
      inspectorMaximized={inspectorMax}
      onInspectorResize={resizeInspector}
      inspectorResizeLabel={nd("nd.resize")}
      onInspectorMeasure={setInspectorMeasured}
      activeTabId={shellTabId}
      onActiveTabChange={setInspectorTabId}
      inspector={(tabId) => (
        <>
          {tabId === "compare" && comparing && threadId && (
            <ComparePane
              target={{
                threadId, tabIds: compareIds(comparing), baseline: comparing.baseline,
                refresh: compareRefresh, titles: compareTitles,
                by: comparing.kind,
              }}
              onBaselineChange={(id) => setCompareSel((prev) => setCompareBaseline(prev, id))}
              onClose={closeCompare}
            />
          )}
          {tabId === "overview" && (
            <>
            <InputsSection
              run={selectedRun}
              slots={(slotsByStep.get(selectedStepId ?? "") ?? []).map((slot) => ({
                ...slot,
                files: filesFor(slot.role, tabData),
              }))}
              upstream={edges
                .filter((e) => e.to === selectedStepId)
                .map((e) => ({
                  step_id: e.from,
                  label: resolveLabel(steps.find((s) => s.step_id === e.from)?.tool ?? e.from),
                }))}
              downstream={edges
                .filter((e) => e.from === selectedStepId)
                .map((e) => ({
                  step_id: e.to,
                  label: resolveLabel(steps.find((s) => s.step_id === e.to)?.tool ?? e.to),
                }))}
              onPick={setPicking}
              onRemove={removeDataset}
              onSelectStep={(id) => pushTab({ selection: [id] })}
            />
            <LineageSection
              stepId={selectedStepId}
              runByStep={nodeByStep}
              resolveLabel={resolveLabel}
              onSelectStep={(id) => pushTab({ selection: [id] })}
            />
            </>
          )}
          {tabId === "run" && selectedStep && (
            <>
            <FailureSection run={selectedRun} />
            <LogsSection nodeId={selectedNodeId} tool={selectedStep.tool} />
            <DiagnosticsSection nodeId={selectedNodeId} />
            <RunsSection
              threadId={threadId ?? null}
              tabId={activeTabId}
              panel={activeTab?.panel ?? "bottom-up"}
              stepId={selectedStepId}
              stepKeys={selectedStepKeys}
              pinnedNodeId={selectedStep?.pinned_run?.node_id ?? null}
              onPin={handlePin}
              refreshKey={selectedRun ? `${selectedRun.node_id}:${selectedRun.status}` : ""}
            />
            </>
          )}
          {tabId === "results" && (
            <React.Fragment key={inspectorResultKey}>
            <FactsSection nodeId={selectedNodeId} />
            <OutputsSection
              nodeId={selectedNodeId}
              outputFiles={selectedRun?.output_files ?? []}
              tool={selectedStep ? registry.byName[selectedStep.tool] : undefined}
              toolName={selectedStep?.tool ?? null}
              running={!!selectedStatus && LIVE_RUN_STATUSES.has(selectedStatus)}
            />
            </React.Fragment>
          )}
          {tabId === "params" && selectedStep && (
            <ParamsSection
              stepId={selectedStep.step_id}
              tool={selectedStep.tool}
              params={selectedStep.params ?? {}}
              threadId={threadId ?? null}
              unavailableReason={
                registry.byName[selectedStep.tool]?.available === false
                  ? registry.byName[selectedStep.tool]?.unavailable_reason ??
                    t("workbench.toolUnavailable")
                  : null
              }
              disabledInSettings={registry.byName[selectedStep.tool]?.enabled === false}
              onChange={updateParams}
            />
          )}
        </>
      )}
      onCanvasDrop={(item) => {
        if (item.kind === "template") {
          void loadTemplate(item.templateId);
          return;
        }
        const local = canvasRef.current?.clientToLocal(item.clientX, item.clientY);
        addTool(item.toolId, local && { x: local.x - NODE_W / 2, y: local.y - NODE_H / 2 });
      }}
      canvas={(handlers) => (
        <div
          data-testid="wb-canvas"
          style={{ width: "100%", height: "100%", position: "relative" }}
          onDragOver={handlers.onDragOver}
          onDrop={handlers.onDrop}
        >
          <GraphCanvas
            ref={canvasRef}
            steps={steps}
            edges={edges}
            positions={positions}
            selectedStepId={selectedStepId}
            litSet={null}
            nodeStatusByStep={nodeByStep}
            dataMissingByStep={dataMissingByStep}
            pinnedSteps={pinnedSteps}
            disabledSteps={disabledSteps}
            inputsByStep={inputsByStep}
            flashSteps={flashSteps}
            revealInset={selectedStepId ? inspectorMeasured || inspectorH : 0}
            onNodeClick={(id) => pushTab({ selection: [id] })}
            onNodeToggle={toggleChosen}
            chosenSteps={chosenSet}
            onNodeEnter={noop}
            onNodeLeave={noop}
            onAddEdge={handleAddEdge}
            validateConnection={validateConnection}
            onPositionChange={(id, x, y) => pushTab({ positions: { ...positions, [id]: { x, y } } })}
            onPaneClick={() => pushTab({ selection: [] })}
            onResetLayout={handleResetLayout}
            resolveLabel={resolveLabel}
            resolveFamily={resolveFamily}
            resolveFamilyColor={familyColor}
          />
          {emptyCanvas}
        </div>
      )}
    >
      {samplesOpen && (
        <SamplesDialog
          project={threadConfig?.workspace ?? null}
          threadId={threadId ?? null}
          activeRef={tabSamples}
          onUse={(next) => pushTab({ samples: next })}
          onClose={() => setSamplesOpen(false)}
        />
      )}
      {picking && (
        <FileTreeBrowser
          mode="file"
          acceptExts={SLOTS[picking].exts}
          // `.d` 是目录：数据槽里整体选择，不进入。
          dirExts={SLOTS[picking].exts.filter((e) => DATA_UNIT_DIR_EXTS.includes(e))}
          // Spectra come by the dozen: tick them all, or every file of a type.
          multiple={SLOTS[picking].multi}
          onSelect={(path) => {
            const role = picking;
            setPicking(null);
            void addDatasets(role, [path]);
          }}
          onSelectMany={(paths) => {
            const role = picking;
            setPicking(null);
            void addDatasets(role, paths);
          }}
          onCancel={() => setPicking(null)}
        />
      )}
    </BasePanel>
  );
}
