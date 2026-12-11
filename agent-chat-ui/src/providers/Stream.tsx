import React, {
  createContext,
  useCallback,
  useContext,
  ReactNode,
  useState,
  useEffect,
  useRef,
  useMemo,
} from "react";
import { useStream } from "@langchain/langgraph-sdk/react";
import { useLiteThreadState } from "@/hooks/useLiteThreadState";
import { useServerHistory } from "@/hooks/useServerHistory";
import { useStoppedHistory } from "@/hooks/useStoppedHistory";
import { Client } from "@langchain/langgraph-sdk";
import { useThreadDigest } from "@/hooks/useThreadDigest";
import { analyzedNodesWithDigest, type ThreadDigest } from "@/lib/thread-digest";
import { type Message } from "@langchain/langgraph-sdk";
import { v4 as uuidv4 } from "uuid";
import {
  uiMessageReducer,
  isUIMessage,
  isRemoveUIMessage,
  type UIMessage,
  type RemoveUIMessage,
} from "@langchain/langgraph-sdk/react-ui";
import { useQueryState } from "nuqs";
import { Input } from "@/components/ui/input";
import { Button } from "@/components/ui/button";
import { LangGraphLogoSVG } from "@/components/icons/langgraph";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import { ArrowRight } from "lucide-react";
import { PasswordInput } from "@/components/ui/password-input";
import { useLang, useT, type Translator } from "@/i18n";
import { getApiKey } from "@/lib/api-key";
import { useThreads } from "./Thread";
import { useEngineReady } from "@/lib/engine-ready";
import { toast } from "sonner";
import {
  applyPendingCheckpointOverride,
  hasExplicitCheckpoint,
  normalizeCheckpointOverride,
  withDurableRun,
  withUiLang,
  type CheckpointOverride,
} from "./stream-submit";
import { emitCustomEvent, isCustomEvent } from "./agui/custom-events";
import type { PlanItem } from "./agui/events";
import { logPollParams, nextLogPollDelay } from "@/lib/log-poll";
import { browseThreadId } from "@/components/thread/shell/tabs/lib/list-dir";
import { resolveSdkApiUrl } from "@/lib/backend-url";

// ── Domain types ──────────────────────────────────────────────────────────────

export type JobNodeState = {
  node_id: string;
  root_id?: string | null;
  job_group_id?: string | null;
  parent_node_id?: string | null;
  tool?: string | null;
  status?: string;
  output_dir?: string | null;
  log_file?: string | null;
  output_files?: string[];
  /** Raw input paths declared on submission. Rendered in the Details tab;
   *  populated by Inspector from TreeNode.input_files[*].path. */
  input_files?: string[];
  warnings?: string[];
  params?: Record<string, unknown>;
  metadata?: Record<string, unknown>;
  cancelled_reason?: string | null;
  exit_code?: number | null;
  error_code?: string | null;
  error_message?: string | null;
  submitted_at?: string | null;
  started_at?: string | null;
  finished_at?: string | null;
  log_tail?: string[];
};

/** Canvas draft DAG synced between agent and React Flow panel
 *  (dual_panel_design §3.4). Source distinguishes who wrote it last. */
export type DraftDag = {
  panel: "top-down" | "bottom-up";
  steps: Array<{ step_id: string; tool: string; params?: Record<string, unknown> }>;
  edges: Array<{ from: string; to: string }>;
  selection?: string[];
  source?: "user" | "agent";
  updated_at?: string;
};

export type StateType = {
  messages: Message[];
  ui?: UIMessage[];
  approval_mode?: "auto" | "interactive";
  draft_dag?: DraftDag | null;
  /**
   * agent 自己的步骤清单（`agent/state.py:111`）。**计划以 state 为真相**
   * （M2 §5.2 P3）：它进 checkpoint，刷新页面还在；`plan_updated` 事件只是
   * 让开着的页面不用轮询就能跟上。计划标签页首屏读这里，之后听事件。
   */
  plan?: PlanItem[];
};

// ── Stream hook ───────────────────────────────────────────────────────────────

const useTypedStream = useStream<
  StateType,
  {
    UpdateType: {
      messages?: Message[] | Message | string;
      ui?: (UIMessage | RemoveUIMessage)[] | UIMessage | RemoveUIMessage;
      context?: Record<string, unknown>;
      approval_mode?: "auto" | "interactive";
      draft_dag?: DraftDag | null;
    };
    CustomEventType:
      | UIMessage
      | RemoveUIMessage
      | { event: string; [key: string]: unknown };
  }
>;

// ── Context type ──────────────────────────────────────────────────────────────

type StreamContextType = ReturnType<typeof useTypedStream> & {
  jobLogs: Record<string, string[]>;
  jobNodeStates: Map<string, JobNodeState>;
  draftApprovalMode: "auto" | "interactive" | null;
  persistedApprovalMode: "auto" | "interactive" | null;
  optimisticApprovalMode: "auto" | "interactive" | null;
  setApprovalMode: (mode: "auto" | "interactive") => Promise<void>;
  analyzingNodeIds: Set<string>;
  analyzedNodeIds: Set<string>;
  analyzeJob: (nodeId: string, toolName: string) => void;
  /** 重读服务器上的线程状态（暂停 / 取消之后用，丢掉过期的本地快照）。 */
  refreshHistory: () => Promise<void>;
  /** Register node states observed outside the chat stream (e.g. drafts
   *  created manually via the tree panel). Feeds directly into the log
   *  poller so their stdout shows up in the Inspector Logs tab. */
  registerExternalNodes: (
    states: Iterable<Partial<JobNodeState> & Pick<JobNodeState, "node_id">>,
  ) => void;
  /** 本线程的聚合摘要；开关关、接口不可用或还在加载时为 null（调用方回退到旧计算）。 */
  threadDigest: ThreadDigest | null;
  /** 摘要请求在路上。计数类基线应等它结束。 */
  threadDigestLoading: boolean;
};

const StreamContext = createContext<StreamContextType | undefined>(undefined);

// ── useJobNodeStates ──────────────────────────────────────────────────────────

// Module-level singleton to keep the "no messages yet" fallback reference
// stable across renders. `[] ?? []` creates a new empty array every call,
// which quietly invalidates every downstream memo/effect that depends on it.
const EMPTY_MESSAGES: Message[] = [];

function mergeJobNodeState(
  existing: JobNodeState | undefined,
  patch: Partial<JobNodeState> & Pick<JobNodeState, "node_id">,
): JobNodeState {
  const next: JobNodeState = existing
    ? { ...existing }
    : { node_id: patch.node_id };
  Object.entries(patch).forEach(([key, value]) => {
    if (value !== undefined) {
      (next as Record<string, unknown>)[key] = value;
    }
  });
  return next;
}

/**
 * Shallow equality for JobNodeState focusing on fields that downstream UI
 * and effects actually read. New fields must be added here when added to
 * JobNodeState, otherwise changes to them will be silently dropped.
 */
function shallowEqualJobNodeState(
  a: JobNodeState,
  b: JobNodeState,
): boolean {
  if (a === b) return true;
  // Compare by primitive fields first (cheap).
  if (
    a.node_id !== b.node_id ||
    a.status !== b.status ||
    a.tool !== b.tool ||
    a.output_dir !== b.output_dir ||
    a.log_file !== b.log_file ||
    a.job_group_id !== b.job_group_id ||
    a.root_id !== b.root_id ||
    a.parent_node_id !== b.parent_node_id ||
    a.submitted_at !== b.submitted_at ||
    a.started_at !== b.started_at ||
    a.finished_at !== b.finished_at ||
    a.error_message !== b.error_message ||
    a.error_code !== b.error_code ||
    a.exit_code !== b.exit_code
  ) {
    return false;
  }
  // Array/object fields: ref equality is enough because mergeJobNodeState
  // only reassigns when a new value is present, so equal refs => unchanged.
  if (a.output_files !== b.output_files) return false;
  if (a.warnings !== b.warnings) return false;
  if (a.params !== b.params) return false;
  if (a.metadata !== b.metadata) return false;
  if (a.log_tail !== b.log_tail) return false;
  return true;
}

function mergeJobNodeStateMaps(
  base: Map<string, JobNodeState>,
  projected: Map<string, JobNodeState>,
): Map<string, JobNodeState> {
  const merged = new Map(base);
  for (const [nodeId, state] of projected.entries()) {
    merged.set(nodeId, mergeJobNodeState(merged.get(nodeId), state));
  }
  return merged;
}

function applyPolledNodeUpdates(
  prev: Map<string, JobNodeState>,
  updates: Map<string, JobNodeState>,
): Map<string, JobNodeState> {
  let dirty = false;
  const next = new Map(prev);
  for (const [id, state] of updates) {
    const existing = next.get(id);
    const merged = mergeJobNodeState(existing, state);
    if (!existing || !shallowEqualJobNodeState(existing, merged)) {
      next.set(id, merged);
      dirty = true;
    }
  }
  return dirty ? next : prev;
}

type LogDeltaFetch =
  | { ok: true; lines?: string[]; offset?: number; done?: boolean; status?: string }
  | { ok: false; status: number | null };

async function fetchNodeLogDelta(outputDir: string, offset: number): Promise<LogDeltaFetch> {
  const params = logPollParams(outputDir, offset, browseThreadId());
  try {
    const res = await fetch(`/api/logs?${params}`);
    if (!res.ok) return { ok: false, status: res.status };
    const data = (await res.json()) as { lines?: string[]; offset?: number; done?: boolean; status?: string };
    return { ok: true, ...data };
  } catch {
    return { ok: false, status: null };
  }
}

export function buildJobNodeStatesMap(
  messages: Message[],
  // 后端摘要里的已有提交（lib/thread-digest）：先垫进去，再叠直播消息。
  seed?: Map<string, JobNodeState>,
): Map<string, JobNodeState> {
  const map = new Map<string, JobNodeState>(seed);
  for (const msg of messages) {
    if (!msg || msg.type !== "tool") continue;
    try {
      const raw =
        typeof msg.content === "string"
          ? msg.content
          : JSON.stringify(msg.content);
      const parsed = JSON.parse(raw) as Record<string, unknown>;
      const kind = parsed.kind as string | undefined;
      const job_ref = parsed.job_ref as Record<string, unknown> | undefined;
      const status = parsed.status as string | undefined;
      const data = parsed.data as Record<string, unknown> | undefined;

      if (!job_ref || typeof job_ref !== "object") continue;

      if (kind === "submission") {
        const rawRefs =
          data?.job_group_id == null &&
          Array.isArray(data?.job_refs) &&
          data.job_refs.length > 0
            ? (data.job_refs as unknown[])
            : [job_ref];
        for (const candidate of rawRefs) {
          if (!candidate || typeof candidate !== "object") continue;
          const ref = candidate as Record<string, unknown>;
          if (!ref.node_id) continue;
          const nodeId = ref.node_id as string;
          const groupId =
            (data?.job_group_id as string | null | undefined) ??
            (ref.job_group_id as string | null | undefined) ??
            ((ref.kind === "workflow" || ref.kind === "pipeline") &&
            typeof ref.job_id === "string" &&
            ref.job_id
              ? ref.job_id
              : undefined);
          map.set(
            nodeId,
            mergeJobNodeState(map.get(nodeId), {
              node_id: nodeId,
              job_group_id: groupId ?? undefined,
              root_id: ref.root_id as string | null | undefined,
              tool: ref.tool as string | null | undefined,
              status: status as string | undefined,
              output_dir:
                (ref.output_dir as string | null | undefined) ??
                (data?.output_dir as string | null | undefined),
              submitted_at: data?.submitted_at as string | null | undefined,
            }),
          );
        }
      }
    } catch {
      // skip unparseable messages
    }
  }
  return map;
}

/**
 * Shallow-compare two JobNodeState maps for the fields we actually read.
 * Returns true iff both maps contain the same node_ids and equivalent values.
 *
 * Used to keep the returned Map reference stable across renders when the
 * LangGraph SDK replaces `streamValue.values.messages` with a new array
 * reference but the underlying tool-message content hasn't changed. Without
 * this, every stream tick invalidates every downstream memo/effect in the
 * tree, turning a single SDK notification into a render storm.
 */
function jobNodeStateMapsEqual(
  a: Map<string, JobNodeState>,
  b: Map<string, JobNodeState>,
): boolean {
  if (a === b) return true;
  if (a.size !== b.size) return false;
  for (const [key, av] of a) {
    const bv = b.get(key);
    if (!bv) return false;
    if (
      av.status !== bv.status ||
      av.tool !== bv.tool ||
      av.output_dir !== bv.output_dir ||
      av.job_group_id !== bv.job_group_id ||
      av.root_id !== bv.root_id ||
      av.submitted_at !== bv.submitted_at
    ) {
      return false;
    }
  }
  return true;
}

/** 摘要 `job_submissions` → 与 `buildJobNodeStatesMap` 同一规则折出的 Map。 */
export function digestJobNodeStates(
  digest: ThreadDigest | null,
): Map<string, JobNodeState> | undefined {
  if (!digest) return undefined;
  const map = new Map<string, JobNodeState>();
  for (const sub of digest.job_submissions) {
    if (!sub?.node_id) continue;
    map.set(
      sub.node_id,
      mergeJobNodeState(map.get(sub.node_id), {
        node_id: sub.node_id,
        job_group_id: sub.job_group_id ?? undefined,
        root_id: sub.root_id,
        tool: sub.tool,
        status: sub.status ?? undefined,
        output_dir: sub.output_dir,
        submitted_at: sub.submitted_at,
      }),
    );
  }
  return map;
}

function useJobNodeStates(
  messages: Message[],
  digest: ThreadDigest | null,
): Map<string, JobNodeState> {
  // Stable-reference wrapper: always recompute, but return the cached ref
  // when the result is structurally equal to the last one. This breaks the
  // render-storm cascade that otherwise invalidates submissionNodeIds,
  // submissionJobGroupIds, jobNodeStates, node-poller effect, and log-poller
  // effect on every single stream tick.
  const cacheRef = useRef<Map<string, JobNodeState>>(new Map());
  const seed = useMemo(() => digestJobNodeStates(digest), [digest]);
  const next = buildJobNodeStatesMap(messages, seed);
  if (jobNodeStateMapsEqual(cacheRef.current, next)) {
    return cacheRef.current;
  }
  cacheRef.current = next;
  return next;
}

function setsEqual(a: Set<string>, b: Set<string>): boolean {
  if (a.size !== b.size) return false;
  for (const item of a) {
    if (!b.has(item)) return false;
  }
  return true;
}

function useAnalyzedNodeIds(messages: Message[], digest: ThreadDigest | null): Set<string> {
  const cacheRef = useRef<Set<string>>(new Set());
  const next = analyzedNodesWithDigest(digest, messages);
  if (setsEqual(cacheRef.current, next)) {
    return cacheRef.current;
  }
  cacheRef.current = next;
  return next;
}

// How many checkpoints of thread history to load. Deliberately tiny.
//
// Every checkpoint carries the WHOLE thread state as it stood at that step, and
// this agent writes one per tool call, so the history grows quadratically with
// the conversation. Measured on a 185-message agent session: 58 MB at 10
// checkpoints, 403 MB at 100, 724 MB at 1000 — the last is past what a browser
// can parse, and the thread simply never rendered (no error, just blank).
//
// Displaying a thread needs only the latest state, which is history[0]. What a
// larger window bought was editing an OLD message: the SDK finds the checkpoint
// where that message first appeared and forks from its parent. With 3, that is
// possible only for messages from the last couple of steps. For anything
// older the edit button is not offered (human.tsx passes canEdit): submitting
// with no parent checkpoint does not edit in place, it runs from the tip of the
// thread and appends the text as a new message.
const HISTORY_CHECKPOINT_LIMIT = 3;

// ── Helpers ───────────────────────────────────────────────────────────────────

async function checkGraphStatus(
  apiUrl: string,
  apiKey: string | null,
  authScheme?: string,
): Promise<boolean> {
  try {
    const headers = new Headers();
    if (apiKey) headers.set("X-Api-Key", apiKey);
    if (authScheme) headers.set("X-Auth-Scheme", authScheme);
    const res = await fetch(`${apiUrl}/info`, { headers });
    return res.ok;
  } catch {
    return false;
  }
}

const TERMINAL_STATUSES = new Set(["COMPLETED", "FAILED", "CANCELLED"]);
/** Log poll interval for a running node while the page is visible. */
const LOG_POLL_MS = 2000;

/** Emit a terminal-state toast for a job node.
 *  Beautified: the tool name is the title, and the node (task) id is shown as a
 *  monospace description line so users can tell which task the toast refers to —
 *  instead of a bare "<tool> completed". */
function notifyNodeTerminal(
  nodeId: string,
  state: JobNodeState | undefined,
  status: string | undefined,
  t: Translator,
) {
  const displayName = (state?.tool ?? "task").toUpperCase();
  const failed = status === "FAILED" || status === "CANCELLED";
  const description = (
    <span className="font-mono text-xs text-muted-foreground">
      {t("stream.taskId")}&nbsp;{nodeId}
    </span>
  );
  if (failed) {
    toast.error(t("stream.taskFailed", { tool: displayName }), { description });
  } else {
    toast.success(t("stream.taskDone", { tool: displayName }), { description });
  }
}

// ── StreamSession ─────────────────────────────────────────────────────────────

const StreamSession = ({
  children,
  apiKey,
  apiUrl,
  assistantId,
  authScheme,
}: {
  children: ReactNode;
  apiKey: string | null;
  apiUrl: string;
  assistantId: string;
  authScheme?: string;
}) => {
  const t = useT();
  // 语言可以随时切；几个稳定回调（deps 为 []）里读 ref，免得闭包钉死第一份翻译。
  const tRef = useRef(t);
  tRef.current = t;
  // 同理：submit 是稳定回调，从 ref 读当前界面语言，切换后下一次运行即用新值。
  const { lang } = useLang();
  const langRef = useRef(lang);
  langRef.current = lang;
  const [threadId, setThreadId] = useQueryState("threadId");
  const { surfaceThread } = useThreads();

  // Log accumulation keyed by node_id
  const jobLogsRef = useRef<Record<string, string[]>>({});
  const [jobLogs, setJobLogs] = useState<Record<string, string[]>>({});

  // Approval mode state: draft (pre-thread), optimistic (mid-update), persisted (confirmed)
  const [draftApprovalMode, setDraftApprovalMode] = useState<
    "auto" | "interactive" | null
  >(null);
  const [optimisticApprovalMode, setOptimisticApprovalMode] = useState<
    "auto" | "interactive" | null
  >(null);
  const [persistedApprovalMode, setPersistedApprovalMode] = useState<
    "auto" | "interactive" | null
  >(null);
  // Holds a mode toggled while the first submit is in-flight (no threadId yet).
  // Applied via threads.updateState once the new threadId arrives.
  const pendingApprovalModeForCreationRef = useRef<"auto" | "interactive" | null>(null);
  const prevThreadIdRef = useRef<string | null>(null);
  const pendingCheckpointOverrideRef = useRef<CheckpointOverride | null>(null);
  const terminalNodeIdsRef = useRef<Set<string>>(new Set());
  const extraNodeIdsRef = useRef<Set<string>>(new Set());
  const expandedGroupIdsRef = useRef<Set<string>>(new Set());
  const nodePollerTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const [polledNodeStates, setPolledNodeStates] = useState<Map<string, JobNodeState>>(new Map());
  // Use refs + a single counter state to avoid new Set references on every
  // render which would cascade through the un-memoized context value and
  // trigger infinite update loops.
  const analyzingNodeIdsSetRef = useRef<Set<string>>(new Set());
  // Bump this counter to force consumers to re-read the analyzing ref.
  const [analyzeRevision, setAnalyzeRevision] = useState(0);
  const bumpAnalyze = useCallback(() => setAnalyzeRevision((r) => r + 1), []);

  // Stable getter derived from the ref — identity changes only when revision bumps.
  const analyzingNodeIds = analyzingNodeIdsSetRef.current;
  void analyzeRevision; // consumed implicitly — keeps the binding live
  const prevIsLoadingRef = useRef(false);

  // submitRef lets the log-polling effect call submit without becoming a dep
  const submitRef = useRef<typeof streamValue.submit | null>(null);
  // Tracks nodes that have already triggered a completion toast this session
  const toastedNodesRef = useRef<Set<string>>(new Set());
  // Snapshotted at mount — used to suppress toasts for nodes whose terminal
  // transition happened *before* this session started (typical page-refresh
  // scenario where the server already shows COMPLETED). A small lookback
  // window (5s) absorbs clock skew between client and server.
  const sessionStartRef = useRef<number>(Date.now());
  const TOAST_FRESHNESS_WINDOW_MS = 5_000;

  // Log polling refs keyed by node_id
  const pollRefsRef = useRef<Map<string, ReturnType<typeof setTimeout>>>(
    new Map(),
  );
  const logOffsetsRef = useRef<Map<string, number>>(new Map());
  // Snapshot of the most recently observed status per node_id. Used to
  // detect rerun: a terminal → non-terminal transition means the user
  // just kicked off a new NodeRun, so any accumulated v(n-1) logs and
  // log-offset bookkeeping must be cleared before the new poller starts.
  const prevStatusByNodeIdRef = useRef<Map<string, string>>(new Map());

  const flushTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const scheduleFlush = useCallback(() => {
    if (!flushTimerRef.current) {
      flushTimerRef.current = setTimeout(() => {
        flushTimerRef.current = null;
        // Only push a new object when the ref snapshot is actually different
        // from the committed state. `appendLog` mutates `jobLogsRef.current`
        // in place and then schedules a flush — but if there's nothing new
        // to flush (e.g. poller ran but returned zero new lines), we skip
        // the setState to avoid unnecessary renders.
        setJobLogs((prev) => {
          const cur = jobLogsRef.current;
          if (prev === cur) return prev;
          const prevKeys = Object.keys(prev);
          const curKeys = Object.keys(cur);
          if (prevKeys.length === curKeys.length) {
            let same = true;
            for (const k of curKeys) {
              if (prev[k] !== cur[k]) {
                same = false;
                break;
              }
            }
            if (same) return prev;
          }
          return { ...cur };
        });
      }, 16);
    }
  }, []);

  const appendLog = useCallback(
    (nodeId: string, line: string) => {
      const existing = jobLogsRef.current[nodeId] ?? [];
      if (existing[existing.length - 1] === line) return;
      jobLogsRef.current = {
        ...jobLogsRef.current,
        [nodeId]: [...existing.slice(-500), line],
      };
      scheduleFlush();
    },
    [scheduleFlush],
  );

  // Clear state on thread change; flush pending approval mode on thread creation
  useEffect(() => {
    const prevThreadId = prevThreadIdRef.current;
    prevThreadIdRef.current = threadId;

    // Thread just created (null → new id): apply any pending mode toggle.
    // The first run may still be active, so retry on 409 (run in progress)
    // with backoff until the run finishes.
    if (!prevThreadId && threadId && pendingApprovalModeForCreationRef.current) {
      const pending = pendingApprovalModeForCreationRef.current;
      const tryUpdate = async () => {
        for (let attempt = 0; attempt < 8; attempt++) {
          try {
            await streamValue.client.threads.updateState(threadId, {
              values: { approval_mode: pending },
            });
            return;
          } catch (err: unknown) {
            const status = (err as { status?: number })?.status;
            if (status === 409) {
              await new Promise((r) => setTimeout(r, 1500 * (attempt + 1)));
              continue;
            }
            return; // non-409 error — give up silently
          }
        }
      };
      void tryUpdate();
    }
    pendingApprovalModeForCreationRef.current = null;

    pollRefsRef.current.forEach((timer) => clearTimeout(timer));
    pollRefsRef.current.clear();
    logOffsetsRef.current.clear();
    jobLogsRef.current = {};
    setJobLogs({});
    toastedNodesRef.current.clear();
    prevStatusByNodeIdRef.current.clear();
    // Re-anchor the freshness window: nodes that finished before we landed on
    // this new thread should be treated as pre-existing, not as new completions.
    sessionStartRef.current = Date.now();
    setDraftApprovalMode(null);
    setOptimisticApprovalMode(null);
    setPersistedApprovalMode(null);
    pendingCheckpointOverrideRef.current = null;
    terminalNodeIdsRef.current.clear();
    extraNodeIdsRef.current.clear();
    expandedGroupIdsRef.current.clear();
    if (nodePollerTimerRef.current) {
      clearTimeout(nodePollerTimerRef.current);
      nodePollerTimerRef.current = null;
    }
    setPolledNodeStates(new Map());
    analyzingNodeIdsSetRef.current = new Set();
    bumpAnalyze();
    prevIsLoadingRef.current = false;
  }, [threadId]); // eslint-disable-line react-hooks/exhaustive-deps

  // Stabilize the options passed to useTypedStream — every field must be
  // reference-stable across renders, otherwise the SDK's internal useEffect
  // chains churn (re-subscribing listeners, re-creating internal state) on
  // every render, which can accumulate stale subscriptions and ultimately
  // trigger React's max-update-depth guard when a submit() fires
  // setStreamValues → notifyListeners over a stale listener set.
  //
  // Rules:
  //   1. Primitive values are fine as-is (apiUrl, threadId, etc.).
  //   2. Objects/arrays MUST be memoized (defaultHeaders).
  //   3. Callbacks MUST be useCallback-wrapped with stable deps.
  //      We route them through refs so the identity stays constant forever.
  // Ref-backed callbacks: identity-stable for the lifetime of the component,
  // while the implementations inside always see the latest closure (via ref
  // update below). This prevents useTypedStream from seeing new callback
  // refs on every render, which would otherwise churn its internal effects.
  const onCustomEventImplRef = useRef(
    // `any` is deliberate — the SDK's exact callback type is generic over
    // the state shape and hard to express inline.
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    (_event: any, _options: any): void => {},
  );
  const onThreadIdImplRef = useRef((_id: string): void => {});

  // Update the impls on every render so they always see the latest closure.
  onCustomEventImplRef.current = (event, options) => {
    if (isUIMessage(event) || isRemoveUIMessage(event)) {
      options.mutate((prev: { ui?: unknown }) => {
        const ui = uiMessageReducer(
          (prev.ui ?? []) as Parameters<typeof uiMessageReducer>[0],
          event,
        );
        return { ...prev, ui };
      });
    } else if (isCustomEvent(event)) {
      // Everything else the backend's _emit() sends ({event, ...}) used to
      // stop right here: this callback handled UI messages and dropped the
      // rest on the floor, silently (m10-0 §6.1, re-verified). Hand it to the
      // bus so panels can subscribe. M2's `plan_updated` is the first
      // consumer; the full AG-UI event union and the collapse of the seven
      // JSON.parse sites stay with m10-b (M10 §6.2).
      emitCustomEvent(event);
    }
  };
  onThreadIdImplRef.current = (id: string) => {
    setThreadId(id);
    // Surface the new thread in Recents immediately (optimistic), then reconcile
    // with the server once the thread is discoverable (see surfaceThread).
    surfaceThread(id);
  };

  // Stable trampolines — created once, identity never changes.
  const onCustomEventStable = useRef(
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    ((event: any, options: any) => onCustomEventImplRef.current(event, options)),
  ).current;
  const onThreadIdStable = useRef(
    (id: string) => onThreadIdImplRef.current(id),
  ).current;

  const defaultHeaders = useMemo(
    () => (authScheme ? { "X-Auth-Scheme": authScheme } : undefined),
    [authScheme],
  );

  // Memoize the entire options object so the SDK's internal effects don't
  // re-run if it happens to use the whole object as a useEffect dep.
  // 瘦状态（开关开且接口可用时才有值，否则 undefined = 今天的内置读取）。
  const lite = useLiteThreadState<StateType>(threadId, HISTORY_CHECKPOINT_LIMIT);
  // 瘦状态没开时用可刷新的全量读取（见 useServerHistory：暂停后要重读真实状态）。
  const historyClient = useMemo(
    () => new Client({ apiUrl, apiKey: apiKey ?? undefined, defaultHeaders }),
    [apiUrl, apiKey, defaultHeaders],
  );
  const serverHistory = useServerHistory<StateType>(
    historyClient,
    lite ? null : threadId,
    HISTORY_CHECKPOINT_LIMIT,
  );
  const threadHistory = lite ?? serverHistory;
  const readFullHistory = useCallback(
    () => threadId
      ? historyClient.threads.getHistory<StateType>(threadId, { limit: HISTORY_CHECKPOINT_LIMIT })
      : Promise.resolve(undefined),
    [historyClient, threadId],
  );
  const { onStop, refreshHistory, clearStopped } = useStoppedHistory(
    threadHistory,
    threadId,
    historyClient,
    lite ? readFullHistory : undefined,
  );

  const streamOptions = useMemo(
    () => ({
      apiUrl,
      apiKey: apiKey ?? undefined,
      assistantId,
      defaultHeaders,
      threadId: threadId ?? null,
      // An explicit limit, not `true` (which the SDK maps to 10). Kept small on
      // purpose — see HISTORY_CHECKPOINT_LIMIT for the size measurements and
      // what a small window gives up.
      fetchStateHistory: { limit: HISTORY_CHECKPOINT_LIMIT },
      // 外部接管线程状态（设计稿 §4.3）：与 fetchStateHistory 同传，SDK 的隐式
      // 分支提交与运行结束后的刷新行为不变，只是 mutate 走瘦接口。
      thread: threadHistory,
      // Batch the SDK's store notifications to the next tick. Heavy streaming
      // fires many synchronous setStreamValues → notifyListeners →
      // forceStoreRerender; without throttling those nest past React's update
      // limit ("Maximum update depth exceeded"). `true` = 0ms (next-tick
      // coalesce), so a synchronous burst becomes one render — no perceptible
      // UI delay.
      throttle: true as const,
      onCustomEvent: onCustomEventStable,
      onThreadId: onThreadIdStable,
      onStop,
    }),
    // Trampolines (onCustomEventStable / onThreadIdStable) are stable by
    // construction so we intentionally omit them from deps.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [apiUrl, apiKey, assistantId, defaultHeaders, threadId, threadHistory, onStop],
  );

  const streamValue = useTypedStream(streamOptions);

  // 聚合摘要（开关关时 digest 恒为 null，不发请求）；每个 run 结束重取一次。
  const {
    digest: threadDigest,
    loading: threadDigestLoading,
    refresh: refreshThreadDigest,
  } = useThreadDigest(threadId);
  const wasStreamingRef = useRef(false);
  useEffect(() => {
    if (wasStreamingRef.current && !streamValue.isLoading) refreshThreadDigest();
    wasStreamingRef.current = streamValue.isLoading;
  }, [streamValue.isLoading, refreshThreadDigest]);

  const streamForJoinRef = useRef(streamValue);
  streamForJoinRef.current = streamValue;

  useEffect(() => {
    const serverApprovalMode = streamValue.values?.approval_mode;
    if (serverApprovalMode) {
      setPersistedApprovalMode(serverApprovalMode);
    }
  }, [streamValue.values?.approval_mode]); // eslint-disable-line react-hooks/exhaustive-deps

  // Derive node states from ToolMessages in conversation history.
  // Use a module-level EMPTY_MESSAGES singleton so the "no messages yet"
  // branch doesn't create a new [] on every render (which would defeat
  // useJobNodeStates' structural cache on cold sessions).
  const messageJobNodeStates = useJobNodeStates(
    streamValue.values?.messages ?? EMPTY_MESSAGES,
    threadDigest,
  );
  const analyzedNodeIds = useAnalyzedNodeIds(
    streamValue.values?.messages ?? EMPTY_MESSAGES,
    threadDigest,
  );

  // node_ids from submission ToolMessages — excludes pipeline sentinels.
  // Pipeline submissions use node_id == job_group_id as a sentinel; these are
  // never real DB nodes so polling /api/nodes for them returns nothing.
  // Step discovery for pipelines happens entirely via /api/job-group.
  const submissionNodeIds = useMemo(
    () =>
      Array.from(messageJobNodeStates.entries())
        .filter(([id, state]) => id !== state.job_group_id)
        .map(([id]) => id),
    [messageJobNodeStates],
  );

  // job_group_ids from pipeline submissions (needed to discover all step nodes)
  const submissionJobGroupIds = useMemo(
    () =>
      Array.from(
        new Set(
          Array.from(messageJobNodeStates.values())
            .map((s) => s.job_group_id)
            .filter((id): id is string => Boolean(id)),
        ),
      ),
    [messageJobNodeStates],
  );

  // Unified node status poller — independent of agent conversation.
  // For pipeline jobs it also expands step nodes via /api/job-group.
  useEffect(() => {
    if (nodePollerTimerRef.current) {
      clearTimeout(nodePollerTimerRef.current);
      nodePollerTimerRef.current = null;
    }

    let cancelled = false;
    // A group needs a query until it has returned its steps, and again while any step is non-terminal.
    const groupPending = (gid: string) =>
      !expandedGroupIdsRef.current.has(gid) ||
      Array.from(extraNodeIdsRef.current).some((id) => !terminalNodeIdsRef.current.has(id));

    const poll = async () => {
      if (document.hidden) {
        nodePollerTimerRef.current = setTimeout(poll, 2000);
        return;
      }
      // All known node_ids: submission seeds + discovered pipeline steps
      const allKnownIds = [
        ...submissionNodeIds,
        ...extraNodeIdsRef.current,
      ];
      const nonTerminalIds = allKnownIds.filter(
        (id) => !terminalNodeIdsRef.current.has(id),
      );

      const activeGroupIds = submissionJobGroupIds.filter(groupPending);

      if (nonTerminalIds.length === 0 && activeGroupIds.length === 0) return;

      try {
        // Fetch individual node statuses + job group expansions in parallel
        const [nodesResult, ...groupResults] = await Promise.all([
          nonTerminalIds.length > 0
            ? fetch(
                `/api/nodes?node_ids=${nonTerminalIds.join(",")}`,
                { cache: "no-store" },
              ).then((r) => (r.ok ? r.json() : { nodes: [] }))
            : Promise.resolve({ nodes: [] }),
          ...activeGroupIds.map((gid) =>
            fetch(`/api/job-group?job_group_id=${gid}`, { cache: "no-store" })
              .then((r) => (r.ok ? r.json() : { nodes: [] }))
              .then((d: { nodes?: Array<Partial<JobNodeState> & Pick<JobNodeState, "node_id">> }) => {
                // Only mark expanded once we have actual step nodes.
                // If the pipeline hasn't submitted steps yet, keep re-querying.
                if ((d.nodes ?? []).length > 0) {
                  expandedGroupIdsRef.current.add(gid);
                }
                return d;
              }),
          ),
        ]);
        if (cancelled) return;

        const allNodes: Array<Partial<JobNodeState> & Pick<JobNodeState, "node_id">> = [
          ...((nodesResult as { nodes?: typeof allNodes }).nodes ?? []),
          ...groupResults.flatMap((r) => r.nodes ?? []),
        ];

        const updates = new Map<string, JobNodeState>();
        for (const node of allNodes) {
          // Register newly discovered pipeline step nodes
          if (!submissionNodeIds.includes(node.node_id)) {
            extraNodeIdsRef.current.add(node.node_id);
          }
          updates.set(node.node_id, mergeJobNodeState(undefined, node as JobNodeState));
          if (
            node.status &&
            TERMINAL_STATUSES.has(node.status) &&
            !terminalNodeIdsRef.current.has(node.node_id)
          ) {
            terminalNodeIdsRef.current.add(node.node_id);
          }
        }

        if (updates.size > 0) setPolledNodeStates((prev) => applyPolledNodeUpdates(prev, updates));
      } catch {
        if (cancelled) return;
      } finally {
        const remaining = [...submissionNodeIds, ...extraNodeIdsRef.current].some(
          (id) => !terminalNodeIdsRef.current.has(id),
        );
        if (!cancelled && (remaining || submissionJobGroupIds.some(groupPending))) {
          nodePollerTimerRef.current = setTimeout(poll, 2000);
        }
      }
    };

    // Start only for an unexpanded or unfinished group or a non-terminal node, not for any group at all.
    const hasWork =
      submissionNodeIds.some((id) => !terminalNodeIdsRef.current.has(id)) ||
      submissionJobGroupIds.some(groupPending);
    if (hasWork) {
      nodePollerTimerRef.current = setTimeout(poll, 500);
    }

    return () => {
      cancelled = true;
      if (nodePollerTimerRef.current) {
        clearTimeout(nodePollerTimerRef.current);
        nodePollerTimerRef.current = null;
      }
    };
  }, [submissionNodeIds, submissionJobGroupIds]);

  // Structural stability layer: even when `polledNodeStates` gets a new
  // reference but its content is identical to the previous merged result,
  // we return the cached Map. This prevents `log-poller` and every downstream
  // effect that depends on `jobNodeStates` from re-running pointlessly.
  const jobNodeStatesCacheRef = useRef<Map<string, JobNodeState>>(new Map());
  const jobNodeStates = useMemo(() => {
    const next = mergeJobNodeStateMaps(messageJobNodeStates, polledNodeStates);
    const prev = jobNodeStatesCacheRef.current;
    if (prev.size === next.size) {
      let equal = true;
      for (const [id, nv] of next) {
        const pv = prev.get(id);
        if (!pv || !shallowEqualJobNodeState(pv, nv)) {
          equal = false;
          break;
        }
      }
      if (equal) return prev;
    }
    jobNodeStatesCacheRef.current = next;
    return next;
  }, [messageJobNodeStates, polledNodeStates]);

  // HTTP log polling per node_id
  useEffect(() => {
    // Detect a rerun (terminal -> non-terminal) and reset the node's log bookkeeping before
    // the new poller starts. Otherwise the Logs tab keeps the previous run's lines and the
    // poller asks /api/logs from v(n-1)'s final byte offset, so v(n) output never appears.
    let didDropLogs = false;
    for (const [nodeId, state] of jobNodeStates.entries()) {
      const curr = state.status;
      if (!curr) continue;
      const prev = prevStatusByNodeIdRef.current.get(nodeId);
      if (prev && TERMINAL_STATUSES.has(prev) && !TERMINAL_STATUSES.has(curr)) {
        logOffsetsRef.current.delete(nodeId);
        toastedNodesRef.current.delete(nodeId);
        const existingTimer = pollRefsRef.current.get(nodeId);
        if (existingTimer) {
          clearTimeout(existingTimer);
          pollRefsRef.current.delete(nodeId);
        }
        if (nodeId in jobLogsRef.current) {
          const { [nodeId]: _dropped, ...rest } = jobLogsRef.current;
          jobLogsRef.current = rest;
          didDropLogs = true;
        }
      }
      prevStatusByNodeIdRef.current.set(nodeId, curr);
    }
    if (didDropLogs) scheduleFlush();

    // Start polling for nodes with output_dir that are not terminal
    for (const [nodeId, state] of jobNodeStates.entries()) {
      const { output_dir, status } = state;
      if (!output_dir) continue;
      if (status && TERMINAL_STATUSES.has(status)) continue;
      if (pollRefsRef.current.has(nodeId)) continue;

      if (!logOffsetsRef.current.has(nodeId)) {
        logOffsetsRef.current.set(nodeId, 0);
      }

      let pollFailures = 0;
      const schedulePoll = (delayMs = LOG_POLL_MS) => {
        const timer = setTimeout(async () => {
          if (document.hidden) return schedulePoll();
          const result = await fetchNodeLogDelta(output_dir, logOffsetsRef.current.get(nodeId) ?? 0);
          if (!result.ok) {
            const next = nextLogPollDelay(result.status, LOG_POLL_MS, pollFailures++);
            if (next !== null) schedulePoll(next);
            return;
          }
          pollFailures = 0;
          if (Array.isArray(result.lines) && result.lines.length > 0) {
            result.lines.forEach((line) => appendLog(nodeId, line));
          }
          if (typeof result.offset === "number") logOffsetsRef.current.set(nodeId, result.offset);
          if (!result.done) return schedulePoll();
          pollRefsRef.current.delete(nodeId);
          if (toastedNodesRef.current.has(nodeId)) return;
          toastedNodesRef.current.add(nodeId);
          const nodeState = jobNodeStates.get(nodeId);
          const finishedAt = nodeState?.finished_at ? Date.parse(nodeState.finished_at) : NaN;
          const isFresh = Number.isNaN(finishedAt) || finishedAt >= sessionStartRef.current - TOAST_FRESHNESS_WINDOW_MS;
          if (isFresh && result.status) notifyNodeTerminal(nodeId, nodeState, result.status, tRef.current);
        }, delayMs);
        pollRefsRef.current.set(nodeId, timer);
      };

      schedulePoll();
    }

    for (const [nodeId, timer] of pollRefsRef.current.entries()) {
      const state = jobNodeStates.get(nodeId);
      if (!state || (state.status && TERMINAL_STATUSES.has(state.status))) {
        clearTimeout(timer);
        pollRefsRef.current.delete(nodeId);
        const out = state?.output_dir;
        if (out) {
          void fetchNodeLogDelta(out, logOffsetsRef.current.get(nodeId) ?? 0).then((result) => {
            if (!result.ok) return;
            if (Array.isArray(result.lines) && result.lines.length > 0) {
              result.lines.forEach((line) => appendLog(nodeId, line));
            }
            if (typeof result.offset === "number") logOffsetsRef.current.set(nodeId, result.offset);
          });
        }
      }
    }

    // Notify for terminal nodes the log poller did not announce: no output_dir (e.g. a format converter), or the
    // node poll saw the end first (the log poll is slower and paused while hidden). An output_dir node
    // never log-polled here did not finish this session. Stale transitions are suppressed as above.
    for (const [nodeId, state] of jobNodeStates.entries()) {
      if (!state.status || !TERMINAL_STATUSES.has(state.status)) continue;
      if (toastedNodesRef.current.has(nodeId)) continue;
      if (state.output_dir && !logOffsetsRef.current.has(nodeId)) continue;
      toastedNodesRef.current.add(nodeId);
      const finishedAt = state.finished_at ? Date.parse(state.finished_at) : NaN;
      const isFreshTransition =
        Number.isNaN(finishedAt) ||
        finishedAt >= sessionStartRef.current - TOAST_FRESHNESS_WINDOW_MS;
      if (!isFreshTransition) continue;
      notifyNodeTerminal(nodeId, state, state.status, tRef.current);
    }

    // No log backfill for finished nodes: it fetched every finished step's log
    // as its message scrolled into the history window (28 requests, megabytes,
    // per page of the cai2019 BU thread) into state nothing renders. A step's
    // log is read where it is shown (the workbench inspector's Logs tab).
  }, [jobNodeStates, appendLog, scheduleFlush]);

  // Same ref-based pattern for streamValue.client so setApprovalMode stays
  // reference-stable (prevents cascading re-renders of context consumers).
  const streamClientRef = useRef(streamValue.client);
  streamClientRef.current = streamValue.client;

  // Flush a stashed approval-mode toggle once the thread actually has a
  // graph run. ``pendingApprovalModeForCreationRef`` can be set two ways:
  //   (a) user toggled before the thread existed (handled by the
  //       thread-change effect above — null → id)
  //   (b) thread existed but had no graph_id yet, so ``updateState``
  //       responded with 400 "no graph ID" and we stashed the mode
  //       (handled here — fires when isLoading flips true or messages
  //       arrive for the first time, i.e. the graph really starts running)
  // Without this, case (b) leaves the toggle only in UI draft — the
  // backend never hears about it, and the first real ``values.approval_mode``
  // from the graph overwrites the user's choice.
  const prevHasRunRef = useRef(false);
  useEffect(() => {
    const hasRun =
      (streamValue.messages?.length ?? 0) > 0 || streamValue.isLoading;
    const justGotFirstRun = !prevHasRunRef.current && hasRun;
    prevHasRunRef.current = hasRun;
    if (
      justGotFirstRun
      && threadId
      && pendingApprovalModeForCreationRef.current
    ) {
      const pending = pendingApprovalModeForCreationRef.current;
      pendingApprovalModeForCreationRef.current = null;
      void (async () => {
        for (let attempt = 0; attempt < 8; attempt++) {
          try {
            await streamClientRef.current.threads.updateState(threadId, {
              values: { approval_mode: pending },
            });
            setPersistedApprovalMode(pending);
            setDraftApprovalMode(null);
            return;
          } catch (err) {
            const status = (err as { status?: number })?.status;
            if (status === 409) {
              await new Promise((r) => setTimeout(r, 1500 * (attempt + 1)));
              continue;
            }
            console.warn("[setApprovalMode] pending flush failed", err);
            return;
          }
        }
      })();
    }
  }, [threadId, streamValue.messages, streamValue.isLoading]);

  // Approval mode toggle — optimistic update with rollback on failure
  const setApprovalMode = useCallback(
    async (mode: "auto" | "interactive") => {
      if (streamForJoinRef.current.isLoading) {
        toast.error(tRef.current("composer.approvalRunning"));
        return;
      }
      if (streamForJoinRef.current.interrupt != null) {
        toast.error(tRef.current("composer.approvalPending"));
        return;
      }
      if (!threadId) {
        setDraftApprovalMode(mode);
        // If a first submit is in-flight, store so it can be applied once threadId arrives
        pendingApprovalModeForCreationRef.current = mode;
        return;
      }
      setOptimisticApprovalMode(mode);
      try {
        const client = streamClientRef.current;
        const update = await client.threads.updateState(threadId, {
          values: { approval_mode: mode },
        });
        let nextCheckpoint = normalizeCheckpointOverride(
          update.configurable as CheckpointOverride | null | undefined,
        );
        if (!nextCheckpoint) {
          const latestState = await client.threads.getState<StateType>(threadId);
          nextCheckpoint = normalizeCheckpointOverride(latestState.checkpoint);
        }
        setPersistedApprovalMode(mode);
        pendingCheckpointOverrideRef.current = nextCheckpoint;
        setOptimisticApprovalMode(null);
      } catch (err) {
        setOptimisticApprovalMode(null);
        // LangGraph returns 409 when updateState collides with an in-flight run,
        // and 400 "no assigned graph ID" when the thread has never run the
        // graph yet. A thread can exist (because the frontend created one)
        // and even have side-effect work in our own JobManager DB, without
        // LangGraph ever attaching a graph_id — that only happens after
        // ``stream.submit`` successfully triggers a run. Until then,
        // ``updateState`` on ``values`` is rejected. Treat both 400 variants
        // of "no graph ID yet" as "stash it in draft, apply on first run" so
        // the toggle feels responsive regardless of which side initialized
        // the thread.
        const status = (err as { status?: number; response?: { status?: number } })?.status
          ?? (err as { response?: { status?: number } })?.response?.status;
        const message = (err as { message?: string })?.message ?? "";
        const isPreRunThread =
          status === 400 && /graph\s*id/i.test(message);
        if (isPreRunThread) {
          setDraftApprovalMode(mode);
          pendingApprovalModeForCreationRef.current = mode;
          return;
        }
        toast.error(
          status === 409
            ? "Conversation is running — wait for it to finish before switching approval mode"
            : "Failed to switch approval mode, please try again",
        );
      }
    },
    [threadId],
  );

  // Keep the SDK's submit function accessible via a ref so our own `submit`
  // wrapper can stay reference-stable across renders. Without this, every
  // stream tick recreates our `submit`, which defeats useCallback memoization
  // downstream and re-fires every effect whose deps include `submit` or
  // `streamValue` (jobsIndicator, messages, etc.).
  const modelThreadRef = useRef(threadId);
  modelThreadRef.current = threadId;
  const streamSubmitRef = useRef(streamValue.submit);
  streamSubmitRef.current = streamValue.submit;

  const submit = useCallback<typeof streamValue.submit>(
    async (values, options) => {
      clearStopped();
      const pendingCheckpointOverride = pendingCheckpointOverrideRef.current;
      const shouldUsePendingCheckpoint =
        pendingCheckpointOverride != null && !hasExplicitCheckpoint(options);
      // 所有发起运行的路径（聊天提交、审批 resume、重新生成、编辑重发、Analyze）
      // 都经过这里，统一带上界面语言。
      // 同理统一不随浏览器断开取消：客户点了批准就关页面，这一轮也要跑完。
      const resolvedOptions = withUiLang(
        withDurableRun(
          applyPendingCheckpointOverride(options, pendingCheckpointOverride),
        ),
        langRef.current,
      );

      try {
        await streamSubmitRef.current(values, resolvedOptions);
      } catch (err) {
        const msg =
          err instanceof Error ? err.message : String(err);
        toast.error(tRef.current("stream.requestFailed"), {
          description: msg,
          duration: 8000,
          richColors: true,
          closeButton: true,
        });
        return;
      }

      if (shouldUsePendingCheckpoint) {
        pendingCheckpointOverrideRef.current = null;
      }
    },
    // Stable: reads SDK submit via ref, and pendingCheckpointOverride via ref.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [],
  );

  // Keep submitRef pointing at our wrapper so closures inside effects don't
  // go stale. Now that `submit` is stable, this effect only fires on mount.
  useEffect(() => {
    submitRef.current = submit;
  }, [submit]);

  // Clear transient analyzing state when the agent run finishes; analyzedNodeIds derives from digest + messages.
  useEffect(() => {
    const isLoading = streamValue.isLoading;
    if (prevIsLoadingRef.current && !isLoading && analyzingNodeIdsSetRef.current.size > 0) {
      analyzingNodeIdsSetRef.current = new Set();
      bumpAnalyze();
    }
    prevIsLoadingRef.current = isLoading;
  }, [streamValue.isLoading, bumpAnalyze]);

  const analyzeJob = useCallback(
    (nodeId: string, toolName: string) => {
      analyzingNodeIdsSetRef.current.add(nodeId);
      bumpAnalyze();
      const analyzeMessages = [
        {
          type: "human" as const,
          // uuidv4() not crypto.randomUUID() — the latter requires a secure context.
          id: uuidv4(),
          content: `[User action] Analyze button on node ${nodeId} (${toolName}, COMPLETED). Analyze this node's results.`,
          additional_kwargs: {
            platform_action: {
              kind: "analyze_node",
              node_id: nodeId,
              tool: toolName,
              status: "COMPLETED",
            },
            display_text: tRef.current("chat.action.analyzeNode"),
            origin: "user_action",
          },
        },
      ];
      submitRef.current?.(
        { messages: analyzeMessages },
        {
          streamMode: ["values"],
          streamSubgraphs: true,
          streamResumable: true,
          optimisticValues: ((prev) => ({
            ...prev,
            messages: [...((prev as Record<string, unknown>).messages as unknown[] ?? []), ...analyzeMessages],
          })) as (prev: Record<string, unknown>) => Record<string, unknown>,
        },
      );
    },
    [bumpAnalyze],
  );

  // Global cleanup on unmount
  useEffect(() => {
    const pollRefs = pollRefsRef.current;
    return () => {
      pollRefs.forEach((timer) => clearTimeout(timer));
      pollRefs.clear();
      if (flushTimerRef.current) clearTimeout(flushTimerRef.current);
      if (nodePollerTimerRef.current) {
        clearTimeout(nodePollerTimerRef.current);
        nodePollerTimerRef.current = null;
      }
    };
  }, []);

  // 引擎还在后台启动（桌面版界面优先）时不探测，更不弹「连接失败」：就绪后才探一次
  const { engine: engineState } = useEngineReady();
  useEffect(() => {
    if (engineState !== "ready") return;
    checkGraphStatus(apiUrl, apiKey, authScheme).then((ok) => {
      if (!ok) {
        toast.error("Failed to connect to LangGraph server", {
          description: () => (
            <p>
              Please ensure your graph is running at <code>{apiUrl}</code> and
              your API key is correctly set (if connecting to a deployed graph).
            </p>
          ),
          duration: 10000,
          richColors: true,
          closeButton: true,
        });
      }
    });
  }, [apiKey, apiUrl, authScheme, engineState]);

  // Lets code outside the chat stream (e.g. the tree panel polling /trees)
  // announce nodes it cares about. We seed polledNodeStates directly from
  // the caller-supplied data (status + output_dir are enough for the log
  // poller) and also enroll the ids so the /api/nodes follow-up poll keeps
  // them warm. Terminal states feed terminalNodeIdsRef so the log poller
  // stops after one backfill.
  const registerExternalNodes = useCallback(
    (states: Iterable<Partial<JobNodeState> & Pick<JobNodeState, "node_id">>) => {
      const materialised: Array<Partial<JobNodeState> & Pick<JobNodeState, "node_id">> = [];
      for (const s of states) {
        if (!s || !s.node_id) continue;
        materialised.push(s);
        extraNodeIdsRef.current.add(s.node_id);
        if (s.status && TERMINAL_STATUSES.has(s.status)) {
          terminalNodeIdsRef.current.add(s.node_id);
        }
      }
      if (materialised.length === 0) return;
      setPolledNodeStates((prev) => {
        let dirty = false;
        const next = new Map(prev);
        for (const state of materialised) {
          const existing = next.get(state.node_id);
          const merged = mergeJobNodeState(existing, state as JobNodeState);
          if (!existing || !shallowEqualJobNodeState(existing, merged)) {
            next.set(state.node_id, merged);
            dirty = true;
          }
        }
        return dirty ? next : prev;
      });
    },
    [],
  );

  const stableActions = useMemo(() => ({
    submit,
    setApprovalMode,
    analyzeJob,
    registerExternalNodes,
  }), [submit, setApprovalMode, analyzeJob, registerExternalNodes]);

  // Bridge the SDK's useStream return into context WITHOUT either footgun:
  //  • DON'T spread ({...streamValue}) — that eagerly reads the `toolProgress`
  //    getter, whose side effect (trackStreamMode("tools")) makes submit request
  //    a "tools" stream mode the backend rejects with HTTP 422 (fatal: the run
  //    stream request fails). We never use tool-progress streaming.
  //  • DON'T expose the bare lazy getters either — `get messages()` recomputes
  //    a NEW array on every access, so a message-heavy thread loops
  //    ("Maximum update depth exceeded") as consumers re-render on the unstable
  //    reference.
  // So: prototype-link to keep getters lazy (toolProgress never read), then
  // snapshot the unstable `messages` once as a stable own property.
  const contextValue = useMemo(() => {
    // Snapshot every field ONCE into a plain object (stable refs → no loop),
    // but SKIP `toolProgress`: reading that getter calls trackStreamMode("tools")
    // and the backend 422s the resulting stream request. We don't use it.
    const snapshot: Record<string, unknown> = {};
    for (const key of Object.keys(streamValue)) {
      if (key === "toolProgress") continue;
      snapshot[key] = (streamValue as unknown as Record<string, unknown>)[key];
    }
    return Object.assign(snapshot as unknown as typeof streamValue, {
      ...stableActions,
      jobLogs,
      jobNodeStates,
      draftApprovalMode,
      persistedApprovalMode,
      optimisticApprovalMode,
      analyzingNodeIds,
      analyzedNodeIds,
      threadDigest,
      threadDigestLoading,
      refreshHistory,
    });
  }, [
    refreshHistory,
    threadDigest,
    threadDigestLoading,
    streamValue,
    stableActions,
    jobLogs,
    jobNodeStates,
    draftApprovalMode,
    persistedApprovalMode,
    optimisticApprovalMode,
    analyzingNodeIds,
    analyzedNodeIds,
  ]);

  return (
    <StreamContext.Provider value={contextValue}>
      {children}
    </StreamContext.Provider>
  );
};

// Default values for the form
const DEFAULT_API_URL = "http://localhost:2024";
const DEFAULT_ASSISTANT_ID = "agent";
const AGENT_BUILDER_AUTH_SCHEME = "langsmith-api-key";

export const StreamProvider: React.FC<{ children: ReactNode }> = ({
  children,
}) => {
  const envApiUrl: string | undefined = process.env.NEXT_PUBLIC_API_URL;
  const envAssistantId: string | undefined = process.env.NEXT_PUBLIC_ASSISTANT_ID;
  const envAuthScheme: string | undefined = process.env.NEXT_PUBLIC_AUTH_SCHEME;

  const [apiUrl, setApiUrl] = useQueryState("apiUrl", {
    defaultValue: envApiUrl || "",
  });
  const [assistantId, setAssistantId] = useQueryState("assistantId", {
    defaultValue: envAssistantId || "",
  });
  const [authScheme, setAuthScheme] = useQueryState("authScheme", {
    defaultValue: envAuthScheme || "",
  });
  const [isAgentBuilder, setIsAgentBuilder] = useState(
    () =>
      (authScheme || envAuthScheme || "").toLowerCase() ===
      AGENT_BUILDER_AUTH_SCHEME,
  );

  const [apiKey, _setApiKey] = useState(() => {
    const storedKey = getApiKey();
    return storedKey || "";
  });

  const setApiKey = (key: string) => {
    window.localStorage.setItem("lg:chat:apiKey", key);
    _setApiKey(key);
  };

  const finalApiUrl = resolveSdkApiUrl(apiUrl || envApiUrl);
  const finalAssistantId = assistantId || envAssistantId;
  const finalAuthScheme = authScheme || envAuthScheme || "";

  if (!finalApiUrl || !finalAssistantId) {
    return (
      <div className="flex min-h-screen w-full items-center justify-center p-4">
        <div className="animate-in fade-in-0 zoom-in-95 bg-background flex max-w-3xl flex-col rounded-lg border shadow-lg">
          <div className="mt-14 flex flex-col gap-2 border-b p-6">
            <div className="flex flex-col items-start gap-2">
              <LangGraphLogoSVG className="h-7" />
              <h1 className="text-xl font-semibold tracking-tight">
                Agent Chat
              </h1>
            </div>
            <p className="text-muted-foreground">
              Welcome to Agent Chat! Before you get started, you need to enter
              the URL of the deployment and the assistant / graph ID.
            </p>
          </div>
          <form
            onSubmit={(e) => {
              e.preventDefault();

              const form = e.target as HTMLFormElement;
              const formData = new FormData(form);
              const apiUrl = formData.get("apiUrl") as string;
              const assistantId = formData.get("assistantId") as string;
              const apiKey = formData.get("apiKey") as string;

              setApiUrl(apiUrl);
              setApiKey(apiKey);
              setAssistantId(assistantId);
              setAuthScheme(isAgentBuilder ? AGENT_BUILDER_AUTH_SCHEME : "");

              form.reset();
            }}
            className="bg-muted/50 flex flex-col gap-6 p-6"
          >
            <div className="flex flex-col gap-2">
              <Label htmlFor="apiUrl">
                Deployment URL<span className="text-rose-500">*</span>
              </Label>
              <p className="text-muted-foreground text-sm">
                This is the URL of your LangGraph deployment. Can be a local, or
                production deployment.
              </p>
              <Input
                id="apiUrl"
                name="apiUrl"
                className="bg-background"
                defaultValue={apiUrl || DEFAULT_API_URL}
                required
              />
            </div>

            <div className="flex flex-col gap-2">
              <Label htmlFor="assistantId">
                Assistant / Graph ID<span className="text-rose-500">*</span>
              </Label>
              <p className="text-muted-foreground text-sm">
                This is the ID of the graph (can be the graph name), or
                assistant to fetch threads from, and invoke when actions are
                taken.
              </p>
              <Input
                id="assistantId"
                name="assistantId"
                className="bg-background"
                defaultValue={assistantId || DEFAULT_ASSISTANT_ID}
                required
              />
            </div>

            <div className="flex flex-col gap-2">
              <Label htmlFor="apiKey">LangSmith API Key</Label>
              <p className="text-muted-foreground text-sm">
                This is <strong>NOT</strong> required if using a local LangGraph
                server. This value is stored in your browser's local storage and
                is only used to authenticate requests sent to your LangGraph
                server.
              </p>
              <PasswordInput
                id="apiKey"
                name="apiKey"
                defaultValue={apiKey ?? ""}
                className="bg-background"
                placeholder="lsv2_pt_..."
              />
            </div>

            <div className="flex flex-col gap-3">
              <div className="flex items-center justify-between gap-4">
                <div className="flex flex-col gap-1">
                  <Label htmlFor="agentBuilderEnabled">
                    Built with Agent Builder
                  </Label>
                  <p className="text-muted-foreground text-sm">
                    Enable this for Agent Builder deployments.
                  </p>
                </div>
                <Switch
                  id="agentBuilderEnabled"
                  checked={isAgentBuilder}
                  onCheckedChange={setIsAgentBuilder}
                />
              </div>
            </div>

            <div className="mt-2 flex justify-end">
              <Button type="submit" size="lg">
                Continue
                <ArrowRight className="size-5" />
              </Button>
            </div>
          </form>
        </div>
      </div>
    );
  }

  return (
    <StreamSession
      apiKey={apiKey}
      apiUrl={finalApiUrl}
      assistantId={finalAssistantId}
      authScheme={finalAuthScheme || undefined}
    >
      {children}
    </StreamSession>
  );
};

export const useStreamContext = (): StreamContextType => {
  const context = useContext(StreamContext);
  if (context === undefined) {
    throw new Error("useStreamContext must be used within a StreamProvider");
  }
  return context;
};

export default StreamContext;
