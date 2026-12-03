/**
 * Direct REST client for submit_dag_oneshot (dual_panel_design §6 / deferred #7).
 * Bypasses chat-as-bus so the canvas can run with a single HTTP call.
 */

export type DagStep = {
  step_id: string;
  tool: string;
  params?: Record<string, unknown>;
  inputs?: Record<string, { from: string }>;
  map_over?: string;
};

export type DatasetContext = {
  labeling?: string;
  acquisition?: string;
  ms2_analyzer?: string;
  high_resolution_ms2?: boolean;
  requires_high_resolution_ms2?: boolean;
  requires_ms2_analyzer?: string;
  requires_labeling_prefixes?: string[];
};

/** What a scoped run keeps around its target step: only that step, it and
 *  everything downstream, or it and everything upstream. */
export type DagRunScope = "single" | "forward" | "to_target";

export type SubmitDagBody = {
  thread_id: string;
  steps: DagStep[];
  edges?: Array<{ from: string; to: string }>;
  raw_paths: string[];
  fasta_path?: string | null;
  overrides?: Record<string, Record<string, unknown>>;
  panel?: "top-down" | "bottom-up";
  idempotency_key?: string;
  tab_id?: string;
  annotation_path?: string | null;
  dataset_context?: DatasetContext;
  /** The step a scoped run is anchored on. Omit to run the whole DAG. */
  target_step_id?: string | null;
  /** Ignored without `target_step_id`. An unknown value is refused by the
   *  backend rather than quietly falling back to "forward". */
  scope?: DagRunScope;
  /** Products to feed a step, instead of its upstream's most recent completed
   *  run — how a pinned version reaches the runner. Keyed by step_id. */
  seed_overrides?: Record<string, string[]>;
  /** The template the graph was loaded from: its data requirements apply to
   *  the run (PF-6). Omit for a graph built by hand. */
  template_id?: string;
  /** The graph-document version the run is meant for; a different current
   *  version is refused. Check and submit send the same one. */
  tab_version?: number;
};

/** A refusal about input files (R1-PROD PD-2): each failed file with why
 *  (`[CODE] detail; …`), the files that passed, and the backend's verdict on
 *  whether the run can go ahead once the failed ones are removed. */
export type BadFile = { path: string; reason: string };
export type RefusedFiles = {
  bad_files?: BadFile[];
  ok_files?: string[];
  resubmit_without_bad_files?: boolean;
};

export type SubmitDagResult =
  | { ok: true; pre_ref: { job_group_id: string; node_id: string; template_id: string } }
  | {
      ok: false;
      error_code: string;
      message: string;
      codes?: string[];
      /** RUN_ACTIVE: the run that holds the tab, when the backend names it. */
      job_group_id?: string;
    } & RefusedFiles;

/** The refusals the run table makes (409 / 503). Decided by `error_code` only:
 *  a message that merely quotes a code is not that refusal. */
export type RefusalKind = "RUN_ACTIVE" | "RUN_RECORD_FAILED" | "STALE_TAB_VERSION" | "other";

export function refusalKind(res: { ok: false; error_code?: string }): RefusalKind {
  const code = res.error_code;
  return code === "RUN_ACTIVE" || code === "RUN_RECORD_FAILED" || code === "STALE_TAB_VERSION"
    ? code
    : "other";
}

/** One key per click on 运行. The backend answers a repeated key with the run
 *  the first request started instead of starting another (P0-6a), which is
 *  what makes resending a submit safe. */
export function newIdempotencyKey(): string {
  const rand =
    typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
      ? crypto.randomUUID()
      : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`;
  return `ui-${rand}`;
}

/** Answers that mean "the request may not have reached the run": worth sending again. */
const RETRYABLE_STATUS = new Set([502, 503, 504]);
/** Resends after the first attempt, and the wait before each. */
export const SUBMIT_RETRY_DELAYS_MS = [500, 1500];

/**
 * POST /dag/submit. A body that carries an `idempotency_key` is resent, with
 * that same key, after a network error or a 502/503/504 — the first attempt
 * may have started the run, and the key stops the resend starting a second.
 * Without a key nothing is resent: a repeat could not be told from a new run.
 */
export async function submitDag(body: SubmitDagBody): Promise<SubmitDagResult> {
  const send = () =>
    fetch("/api/dag/submit", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
    });
  const delays = body.idempotency_key ? SUBMIT_RETRY_DELAYS_MS : [];
  for (let attempt = 0; ; attempt++) {
    let data: SubmitDagResult | null = null;
    let status = 0;
    let failure: unknown = null;
    try {
      const r = await send();
      status = r.status;
      // A body that cannot be read is treated like a lost connection.
      data = (await r.json()) as SubmitDagResult;
    } catch (e) {
      failure = e;
    }
    const retryable = failure !== null || RETRYABLE_STATUS.has(status);
    if (!retryable || attempt >= delays.length) {
      if (failure !== null) throw failure;
      return data as SubmitDagResult;
    }
    await new Promise((resolve) => setTimeout(resolve, delays[attempt]));
  }
}

export type DagPreflightIssue = {
  severity: "error" | "warning";
  code: string;
  field: string;
  message: string;
};

export type DagExecutionPlan = {
  requires_confirmation: boolean;
  implicit_dependencies: Array<{
    from: string;
    to: string;
    wiring: string;
    reason: string;
  }>;
};

export type DagPreflightResult = {
  valid: boolean;
  errors: DagPreflightIssue[];
  warnings: DagPreflightIssue[];
  execution_plan: DagExecutionPlan;
} & RefusedFiles;

export async function preflightDag(
  body: SubmitDagBody,
): Promise<DagPreflightResult> {
  const r = await fetch("/api/dag/preflight", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  });
  return (await r.json()) as DagPreflightResult;
}
