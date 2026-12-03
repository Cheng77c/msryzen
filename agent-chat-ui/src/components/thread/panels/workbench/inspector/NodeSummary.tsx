// NodeSummary — the inspector's head (docs/design/workbench-node-detail.md §3.1).
//
// It stays put while the sections below scroll, and answers the questions a
// selection is made for: which step this is, what state it is in, when it
// last ran and for how long, and — in one line — why it failed, what it still
// needs, or what it produced, with the way there beside it. The actions that
// apply to the step as a whole sit on its first row.
"use client";

import React, { useEffect, useState } from "react";
import { Copy, Maximize2, Minimize2, Play, X } from "lucide-react";

import { useT } from "@/i18n";
import { useNodeDetailT, type NodeDetailKey, type NodeDetailT } from "@/i18n/node-detail";
import { useVisibleT } from "@/i18n/workbench-visible";
import { formatSmart } from "@/lib/time";

import { runStatusLabel } from "../lib/runStatus";
import { statusWithShards, type ShardSummary } from "../lib/shards";

/** When a run was submitted, started and finished (ISO strings from /nodes). */
export type RunTimes = {
  submitted_at?: string | null;
  started_at?: string | null;
  finished_at?: string | null;
};

type Tone = "idle" | "live" | "ok" | "fail" | "muted";

/** A backend run status → its label and tone. Null is a step never run. */
export function statusView(status: string | null): { key: NodeDetailKey | null; raw: string; tone: Tone } {
  switch (status) {
    case null:
    case "":
      return { key: "nd.status.idle", raw: "", tone: "idle" };
    case "PENDING":
    case "QUEUED":
      return { key: "nd.status.queued", raw: status, tone: "live" };
    case "PENDING_RESOURCE":
      return { key: "nd.status.waitingResource", raw: status, tone: "live" };
    case "RUNNING":
      return { key: "nd.status.running", raw: status, tone: "live" };
    case "COMPLETED":
      return { key: "nd.status.done", raw: status, tone: "ok" };
    case "FAILED":
    case "SUBMIT_FAILED":
      return { key: "nd.status.failed", raw: status, tone: "fail" };
    case "CANCELLED":
      return { key: "nd.status.cancelled", raw: status, tone: "muted" };
    case "CANCEL_REQUESTED":
      return { key: "nd.status.stopping", raw: status, tone: "live" };
    case "INTERRUPTED":
      return { key: "nd.status.interrupted", raw: status, tone: "muted" };
    default:
      // A status this build does not know: shown as the backend wrote it.
      return { key: null, raw: status, tone: "muted" };
  }
}

/** Seconds → "1 分 34 秒" / "2 小时 5 分" / "48 秒". */
export function formatDuration(seconds: number, nd: NodeDetailT): string {
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return nd("nd.dur.sec", { s });
  const m = Math.floor(s / 60);
  if (m < 60) return s % 60 === 0 ? nd("nd.dur.min", { m }) : nd("nd.dur.minSec", { m, s: s % 60 });
  return nd("nd.dur.hourMin", { h: Math.floor(m / 60), m: m % 60 });
}

export function StatusChip({
  status,
  testId,
  shards,
}: {
  status: string | null;
  testId?: string;
  /** A step that fans out: "失败 · 2/3" instead of the bare word. */
  shards?: ShardSummary | null;
}) {
  const nd = useNodeDetailT();
  const tv = useVisibleT();
  const v = statusView(status);
  return (
    <span className={`nd-status nd-status--${v.tone}`} data-testid={testId} data-status={v.raw || "IDLE"}>
      {status === "RUNNING" ? <span className="nd-status__spin" aria-hidden /> : <span className="nd-status__dot" aria-hidden />}
      {status
        ? statusWithShards(runStatusLabel(status, tv), shards, tv, status === "FAILED")
        : v.key ? nd(v.key) : v.raw.toLowerCase()}
    </span>
  );
}

/** The section a verdict's link opens. */
export type SectionId = "overview" | "params" | "run" | "results";

export type SummaryVerdict =
  | { kind: "disabled" }
  | { kind: "unavailable"; reason: string }
  | { kind: "failed"; message: string | null }
  | { kind: "needs"; what: string }
  | { kind: "outputs"; count: number };

/** The one line under the status, by priority (design §3.3). */
export function pickVerdict(input: {
  status: string | null;
  disabled: boolean;
  unavailable: string | null;
  errorMessage: string | null;
  needs: string | null;
  outputCount: number;
}): SummaryVerdict | null {
  if (input.disabled) return { kind: "disabled" };
  if (input.unavailable) return { kind: "unavailable", reason: input.unavailable };
  if (statusView(input.status).tone === "fail") {
    return { kind: "failed", message: input.errorMessage };
  }
  if (input.needs) return { kind: "needs", what: input.needs };
  if (input.status === "COMPLETED") return { kind: "outputs", count: input.outputCount };
  return null;
}

export function NodeSummary({
  title,
  family,
  status,
  shards,
  times,
  verdict,
  pinned,
  disabled,
  needsData,
  canRun,
  maximized,
  onRun,
  onFork,
  onToggleMaximize,
  onClose,
  onGo,
}: {
  title: string;
  family: string;
  status: string | null;
  shards?: ShardSummary | null;
  times: RunTimes | null;
  verdict: SummaryVerdict | null;
  pinned: boolean;
  disabled: boolean;
  needsData: boolean;
  /** Whether 运行此步 can start (not while it runs, not for a tool that cannot). */
  canRun: boolean;
  maximized: boolean;
  onRun: () => void;
  onFork: () => void;
  onToggleMaximize: () => void;
  onClose: () => void;
  onGo: (section: SectionId) => void;
}) {
  const t = useT();
  const nd = useNodeDetailT();
  const live = statusView(status).tone === "live";

  // While it runs, the elapsed time moves on its own.
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!live) return;
    const id = setInterval(() => setNow(Date.now()), 5000);
    return () => clearInterval(id);
  }, [live]);

  const started = times?.started_at ?? times?.submitted_at ?? null;
  const startMs = started ? Date.parse(started) : NaN;
  const endMs = times?.finished_at ? Date.parse(times.finished_at) : NaN;
  let meta: string | null = null;
  if (status && !Number.isNaN(startMs)) {
    const when = formatSmart(started);
    if (live) {
      meta = `${nd("nd.meta.startedAt", { time: when ?? "" })} · ${nd("nd.meta.elapsed", {
        duration: formatDuration((now - startMs) / 1000, nd),
      })}`;
    } else if (!Number.isNaN(endMs)) {
      meta = `${when} · ${nd("nd.meta.took", { duration: formatDuration((endMs - startMs) / 1000, nd) })}`;
    } else {
      meta = when;
    }
  }

  return (
    <div className="wb-insp-head nd-head">
      <div className="nd-head__top">
        <h3 className="wb-insp-head__title">{title}</h3>
        <span className="wb-insp-head__fam">{family}</span>
        <div className="nd-head__actions">
          <button
            type="button"
            className="nd-btn nd-btn--primary"
            data-testid="nd-run-step"
            aria-label={t("workbench.scope.single")}
            title={canRun ? t("workbench.scopeDesc.single") : nd("nd.runStepBlocked")}
            disabled={!canRun}
            onClick={onRun}
          >
            <Play size={11} fill="currentColor" aria-hidden />
            <span className="nd-btn__label">{t("workbench.scope.single")}</span>
          </button>
          <button
            type="button"
            className="nd-btn wb-insp-head__dup"
            aria-label={t("workbench.fork")}
            title={t("workbench.forkTitle")}
            onClick={onFork}
          >
            <Copy size={13} strokeWidth={1.6} aria-hidden />
            <span className="nd-btn__label">{t("workbench.fork")}</span>
          </button>
          <button
            type="button"
            className="nd-btn nd-btn--icon"
            data-testid="nd-maximize"
            aria-pressed={maximized}
            aria-label={maximized ? nd("nd.restore") : nd("nd.maximize")}
            title={maximized ? nd("nd.restore") : nd("nd.maximize")}
            onClick={onToggleMaximize}
          >
            {maximized ? (
              <Minimize2 size={13} strokeWidth={1.6} aria-hidden />
            ) : (
              <Maximize2 size={13} strokeWidth={1.6} aria-hidden />
            )}
          </button>
          <button
            type="button"
            className="nd-btn nd-btn--icon wb-insp-head__close"
            aria-label={t("workbench.closeInspector")}
            title={t("workbench.closeEsc")}
            onClick={onClose}
          >
            <X size={14} strokeWidth={1.6} aria-hidden />
          </button>
        </div>
      </div>

      <div className="nd-head__meta">
        <StatusChip status={status} shards={shards} testId="nd-status" />
        {meta && <span className="nd-head__time" data-testid="nd-run-meta">{meta}</span>}
        {needsData && verdict?.kind !== "needs" && <span className="nd-flag nd-flag--warn">{nd("nd.flag.needsData")}</span>}
        {pinned && <span className="nd-flag" data-testid="nd-flag-pinned">{nd("nd.flag.pinned")}</span>}
        {disabled && verdict?.kind !== "disabled" && <span className="nd-flag nd-flag--warn">{nd("nd.flag.disabled")}</span>}
      </div>

      {verdict && <Verdict verdict={verdict} onGo={onGo} />}
    </div>
  );
}

function Verdict({ verdict, onGo }: { verdict: SummaryVerdict; onGo: (s: SectionId) => void }) {
  const t = useT();
  const nd = useNodeDetailT();
  let tone = "muted";
  let text: string;
  let go: { section: SectionId; label: string } | null = null;
  switch (verdict.kind) {
    case "disabled":
      tone = "warn";
      text = t("workbench.params.disabledInSettings");
      break;
    case "unavailable":
      tone = "warn";
      text = t("workbench.params.unavailable", { reason: verdict.reason });
      break;
    case "failed":
      tone = "fail";
      text = verdict.message || nd("nd.verdict.failed");
      go = { section: "run", label: nd("nd.go.logs") };
      break;
    case "needs":
      tone = "warn";
      text = nd("nd.verdict.needs", { what: verdict.what });
      go = { section: "overview", label: nd("nd.go.pick") };
      break;
    case "outputs":
      text =
        verdict.count > 0
          ? nd("nd.verdict.outputs", { count: verdict.count })
          : nd("nd.verdict.noOutputs");
      if (verdict.count > 0) go = { section: "results", label: nd("nd.go.results") };
      break;
  }
  return (
    <div className={`nd-verdict nd-verdict--${tone}`} data-testid="nd-verdict" data-kind={verdict.kind}>
      <span className="nd-verdict__text" title={text}>{text}</span>
      {go && (
        <button type="button" className="nd-link" onClick={() => onGo(go.section)}>
          {go.label}
        </button>
      )}
    </div>
  );
}
