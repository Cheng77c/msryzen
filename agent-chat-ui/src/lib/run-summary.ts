// The back end's one-line account of a graph's latest run (`run_summary` in the
// `/dag-tab-status` response, design tab-session-naming-a §2.4) and the
// deterministic wording built from it: the state dot, the failure line and the
// run label. No model is involved. Every field may be missing (an older back
// end); a missing summary means "fall back to the old behaviour".

import { hasRunWord, zhRunT, type RunT } from "@/i18n/run-wording";

export type RunSummaryStatus = "not_run" | "running" | "completed" | "failed" | "interrupted" | "cancelled";

export interface FirstFailure {
  step_id: string;
  label: string;
  error_code: string | null;
  reason: string;
}

export interface RunSummary {
  run_index: number;
  run_count: number;
  status: RunSummaryStatus;
  finished_at: string | null;
  steps_total: number;
  steps_completed: number;
  steps_failed: number;
  first_failure: FirstFailure | null;
  /** true: steps changed after the run; false: unchanged; null: the back end cannot tell. */
  modified_since_run: boolean | null;
}

const STATUSES: ReadonlySet<string> = new Set(["not_run", "running", "completed", "failed", "interrupted", "cancelled"]);

const count = (v: unknown): number => (typeof v === "number" && Number.isFinite(v) && v >= 0 ? Math.floor(v) : 0);

/** Wire JSON → RunSummary; null when it is absent or its status is not one we know. */
export function normalizeRunSummary(raw: unknown): RunSummary | null {
  if (!raw || typeof raw !== "object") return null;
  const r = raw as Record<string, unknown>;
  if (typeof r.status !== "string" || !STATUSES.has(r.status)) return null;
  const f = r.first_failure && typeof r.first_failure === "object" ? (r.first_failure as Record<string, unknown>) : null;
  return {
    run_index: count(r.run_index),
    run_count: count(r.run_count),
    status: r.status as RunSummaryStatus,
    finished_at: typeof r.finished_at === "string" ? r.finished_at : null,
    steps_total: count(r.steps_total),
    steps_completed: count(r.steps_completed),
    steps_failed: count(r.steps_failed),
    first_failure: f
      ? {
          step_id: typeof f.step_id === "string" ? f.step_id : "",
          label: typeof f.label === "string" ? f.label : "",
          error_code: typeof f.error_code === "string" ? f.error_code : null,
          reason: typeof f.reason === "string" ? f.reason : "",
        }
      : null,
    modified_since_run: typeof r.modified_since_run === "boolean" ? r.modified_since_run : null,
  };
}

/** A string that changes whenever what the summary shows changes. */
export const summaryKey = (s: RunSummary | null): string => (s ? JSON.stringify(s) : "");

/** Short label for an `error_code`; null for a code that has none (no label is shown then). */
export function errorCodeLabel(code: string | null | undefined, t: RunT = zhRunT): string | null {
  const key = `run.code.${code ?? ""}`;
  return code && hasRunWord(key) ? t(key) : null;
}

export const REASON_MAX = 80;

/** First line of the tool's own words, cut to `REASON_MAX` characters (an ellipsis marks the cut). */
export function reasonLine(message: string | null | undefined): string {
  const first = (message ?? "").split(/\r?\n/).map((l) => l.trim()).find((l) => l.length > 0) ?? "";
  const chars = [...first];
  return chars.length > REASON_MAX ? `${chars.slice(0, REASON_MAX).join("")}…` : first;
}

/** `退出码非零（Fatal error …）`; the label alone when the tool said nothing, the words alone when the code has no label. */
export function failureReason(f: FirstFailure, t: RunT = zhRunT): string {
  const label = errorCodeLabel(f.error_code, t);
  const words = reasonLine(f.reason);
  if (label && words) return t("run.reason", { label, words });
  return label ?? words;
}

/** `第 3 次运行失败 · 失败于「X!Tandem」：退出码非零（…），等 2 步失败`; null unless the run failed. */
export function failureLine(s: RunSummary | null, t: RunT = zhRunT): string | null {
  if (!s || s.status !== "failed") return null;
  const parts: string[] = [s.run_index > 0 ? t("run.failHead", { n: s.run_index }) : t("run.failHeadNoIndex")];
  const f = s.first_failure;
  if (f && f.label) {
    const reason = failureReason(f, t);
    parts.push(reason ? t("run.failStepReason", { label: f.label, reason }) : t("run.failStep", { label: f.label }));
  }
  const line = parts.join(" · ");
  return s.steps_failed > 1 ? t("run.failMore", { line, n: s.steps_failed }) : line;
}

/** `HH:MM` in local time; empty when the timestamp does not parse. */
export function clockOf(iso: string | null | undefined): string {
  const ms = Date.parse(iso ?? "");
  if (!Number.isFinite(ms)) return "";
  const d = new Date(ms);
  const p = (n: number) => String(n).padStart(2, "0");
  return `${p(d.getHours())}:${p(d.getMinutes())}`;
}

/** A run in the run list (§2.4: `steps_completed`, `steps_failed`, `first_failure.label` added to each item). */
export interface RunListItem {
  run_index: number;
  status: RunSummaryStatus;
  finished_at?: string | null;
  steps_total?: number;
  steps_completed?: number;
  steps_failed?: number;
  first_failure?: { label?: string } | null;
}

/** One readable line per run: `第 2 次 · 完成 3/3 · 12:15`, `第 3 次 · 失败于「X!Tandem」· 12:34`, `第 4 次 · 运行中 1/3`. */
export function runLabel(r: RunListItem, t: RunT = zhRunT): string {
  const total = r.steps_total ?? 0;
  const done = r.steps_completed ?? 0;
  const head = t("run.item.head", { n: r.run_index });
  const clock = clockOf(r.finished_at);
  const tail = (...xs: string[]) => [head, ...xs.filter(Boolean)].join(" · ");
  switch (r.status) {
    case "completed":
      return tail(total > 0 ? t("run.item.done", { done, total }) : t("run.item.doneNoTotal"), clock);
    case "failed": {
      const label = r.first_failure?.label;
      // The design's own example writes this one without a space before the clock.
      return tail((label ? t("run.item.failedAt", { label }) : t("run.item.failed")) + (clock ? `· ${clock}` : ""));
    }
    case "running":
      return tail(total > 0 ? t("run.item.running", { done, total }) : t("run.item.runningNoTotal"));
    case "cancelled":
      return tail(t("run.item.cancelled"), clock);
    case "interrupted":
      return tail(t("run.item.interrupted"), clock);
    default:
      return tail(t("run.item.notRun"));
  }
}

/** The dots this summary can add to the old five; `modified` is drawn only when the back end says so. */
export type SummaryDot = "completed" | "notRun" | "modified";

export function summaryDot(s: RunSummary | null, hasSteps: boolean): SummaryDot | null {
  if (!s || !hasSteps) return null;
  if (s.status === "not_run") return "notRun";
  if (s.status === "completed") return s.modified_since_run === true ? "modified" : "completed";
  return null;
}

/** Hover text for a dot the summary decides; null for the old states (they keep their plain label). */
export function dotDetail(dot: string | null, s: RunSummary | null, t: RunT = zhRunT): string | null {
  if (!s) return null;
  if (dot === "failed") return failureLine(s, t);
  if (dot === "completed") {
    const c = clockOf(s.finished_at);
    return c ? t("run.hover.completed", { clock: c }) : t("run.hover.completedNoClock");
  }
  return null;
}
