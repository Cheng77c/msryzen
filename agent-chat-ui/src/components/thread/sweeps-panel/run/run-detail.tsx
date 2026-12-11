"use client";

/**
 * AutoSearch run page, one column, read top to bottom: header with controls
 * and the "Findings N" button, the summary (number, goal, budget, joint
 * schedule, interactive chart), the outcome details (finished runs, folded),
 * the compact round list, and the runner log. Hovering a chart point
 * highlights its round; clicking it opens that round. Findings live in a
 * drawer so the round list stays short.
 */
import { useState } from "react";
import { ArrowLeft, ChevronRight, X } from "lucide-react";
import { toast } from "sonner";
import { useQueryState } from "nuqs";
import { Button } from "@/components/ui/button";
import { abortSweep, deleteSweep, pauseSweep, resumeSweep } from "@/lib/sweep-api";
import type { HarnessEvidenceResponse, SweepResults, SweepStatus, WorldStateSnapshot } from "@/lib/sweep-types";
import { useT } from "@/i18n";
import { useAutosearchT } from "@/i18n/autosearch";
import { useToolRegistrySnapshot } from "@/lib/tool-registry/useToolRegistry";
import { FindingsDrawer } from "./findings-drawer";
import { formatAutosearchMode } from "./format";
import { isHarnessV2, resolveHarnessHeaderMeta } from "./harness-helpers";
import { LogViewer } from "./log-viewer";
import { OutcomeCard } from "./outcome-card";
import { RoundList } from "./round-list";
import { RunSummary } from "./run-summary";
import { RunProgress } from "./run-progress";
import { RunStatusBand } from "./run-status";
import { useRunData } from "./use-run-data";

type RunHeaderTitleProps = {
  runId: string;
  modeLabel: string | null;
  status: SweepStatus | null | undefined;
  worldState: WorldStateSnapshot | null;
  evidence: HarnessEvidenceResponse | null;
  results: SweepResults | null;
};

function RunHeaderTitle(props: RunHeaderTitleProps) {
  const { runId, modeLabel, status, worldState, evidence, results } = props;
  const as = useAutosearchT();
  const header = resolveHarnessHeaderMeta(status, worldState, evidence, results?.program_metadata);

  return (
    <div className="min-w-0">
      {header.programTitle ? (
        <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5">
          <span className="truncate text-[13px] font-semibold text-foreground" data-testid="run-program-title">
            {header.programTitle}
          </span>
          <span className="truncate font-mono text-[11px] text-fg-subtle">{runId}</span>
        </div>
      ) : (
        <div className="truncate font-mono text-[13px] text-foreground">{runId}</div>
      )}
      <div className="flex flex-wrap items-center gap-1.5">
        {modeLabel && <span className="truncate text-[12px] text-fg-subtle">{modeLabel}</span>}
        {header.phase && (
          <span
            className="rounded-full bg-muted px-2 py-0.5 font-mono text-[11px] text-fg-muted"
            data-testid="run-phase-badge"
          >
            {as("as.harness.phaseBadge", { phase: header.phase })}
          </span>
        )}
        {header.showEvidence && (
          <span
            className="rounded-full bg-muted px-2 py-0.5 font-mono text-[11px] tabular-nums text-fg-muted"
            data-testid="run-evidence-badge"
          >
            {as("as.harness.evidenceCount", { n: header.evidenceCount ?? 0 })}
          </span>
        )}
      </div>
    </div>
  );
}

type RunStatusBannersProps = {
  state: SweepStatus["state"] | undefined;
  status: SweepStatus | null | undefined;
  runDeleted: boolean;
  connectionLost: boolean;
  consecutiveFailures: number;
  error: Error | null;
};

function RunStatusBanners(props: RunStatusBannersProps) {
  const { state, status, runDeleted, connectionLost, consecutiveFailures, error } = props;
  const t = useT();
  const as = useAutosearchT();
  return (
    <>
      {state === "INTERRUPTED" && (
        <p className="border-b border-line px-6 py-2 text-[13px] text-danger">
          {t("sweep.banner.interrupted", {
            reason: t(
              status?.interrupt_reason === "stale_heartbeat"
                ? "sweep.interrupt.noHeartbeat"
                : "sweep.interrupt.processExited",
            ),
          })}
        </p>
      )}
      {state === "CREATED" && status?.queued && (
        <p className="border-b border-line px-6 py-2 text-[13px] text-fg-muted">{as("as.queue.explanation")}</p>
      )}
      {runDeleted && (
        <p className="border-b border-line px-6 py-2 text-[13px] text-fg-muted">{t("sweep.banner.runGone")}</p>
      )}
      {!runDeleted && connectionLost && (
        <p className="border-b border-line px-6 py-2 text-[13px] text-warning">
          {t("sweep.banner.connectionLost", { count: consecutiveFailures })}
        </p>
      )}
      {error && !status && !connectionLost && (
        <p className="border-b border-line px-6 py-2 text-[13px] text-danger">
          {as("as.loadFailed", { message: error.message })}
        </p>
      )}
    </>
  );
}

type RunDetailProps = {
  runId: string;
  onBack: () => void;
  onClose: () => void;
};

export function RunDetail({ runId, onBack, onClose }: RunDetailProps) {
  const t = useT();
  const [threadId] = useQueryState("threadId");
  const as = useAutosearchT();
  const data = useRunData(runId);
  const { view, status: statusQ } = data;
  const status = statusQ.data;
  const state = status?.state;
  const [busy, setBusy] = useState(false);
  const [selected, setSelected] = useState<number | null>(null);
  const [hovered, setHovered] = useState<number | null>(null);
  const [drawer, setDrawer] = useState(false);
  const [outcomeOpen, setOutcomeOpen] = useState(false);
  const wsEvCount = Array.isArray(data.worldState?.evidence) ? data.worldState.evidence.length : undefined;
  const evidenceTotal = data.evidence?.total ?? wsEvCount ?? status?.evidence_count ?? 0;
  const findingCount = (view?.findings.length ?? 0) + evidenceTotal;

  const runDeleted = statusQ.settled && status === null && statusQ.consecutiveFailures === 0 && statusQ.error === null;
  const connectionLost = statusQ.consecutiveFailures >= 2;

  async function act(label: string, fn: () => Promise<unknown>, done?: string) {
    setBusy(true);
    try {
      await fn();
      if (done) toast.success(done);
      await data.refetch.status();
    } catch (e) {
      toast.error(as("as.actionFailed", { action: label, message: (e as Error).message }));
    } finally {
      setBusy(false);
    }
  }

  const snap = useToolRegistrySnapshot();
  const modeLabel = status?.mode ? formatAutosearchMode(status.mode, snap, as) : null;
  const stateWord = state
    ? state === "CREATED" && status?.queued
      ? as("as.queue.label")
      : state === "RUNNING" && status?.latest_cycle_id
      ? as("as.head.runningCycle", { n: status.latest_cycle_id })
      : t(`sweep.state.${state}`)
    : null;

  return (
    <div className="flex h-full w-full min-h-0 flex-col bg-card" data-testid="run-detail">
      <header className="flex min-h-14 shrink-0 flex-wrap items-center gap-x-3 gap-y-1 border-b border-line px-4 py-2">
        <button
          type="button"
          onClick={onBack}
          className="grid size-8 place-items-center rounded-lg text-fg-muted hover:bg-muted hover:text-foreground"
          aria-label={as("as.backToList")}
        >
          <ArrowLeft className="size-4" />
        </button>
        <RunHeaderTitle
          runId={runId}
          modeLabel={modeLabel}
          status={status}
          worldState={data.worldState}
          evidence={data.evidence}
          results={data.results}
        />
        <div className="flex-1" />
        {state === "RUNNING" && (
          <>
            <Button size="sm" variant="outline" disabled={busy} onClick={() => act(as("as.act.pause"), () => pauseSweep(runId), as("as.pauseRequested"))}>
              {as("as.act.pause")}
            </Button>
            <Button size="sm" variant="ghost" disabled={busy} onClick={() => window.confirm(as("as.confirmAbort")) && act(as("as.act.abort"), () => abortSweep(runId), as("as.aborted"))}>
              {as("as.act.abort")}
            </Button>
          </>
        )}
        {(state === "PAUSED" || state === "INTERRUPTED") && (
          <>
            <Button size="sm" variant="brand" disabled={busy} onClick={() => act(as("as.act.resume"), () => resumeSweep(runId), as("as.resumed"))}>
              {as("as.act.resume")}
            </Button>
            <Button size="sm" variant="ghost" disabled={busy} onClick={() => window.confirm(as("as.confirmAbort")) && act(as("as.act.abort"), () => abortSweep(runId), as("as.aborted"))}>
              {as("as.act.abort")}
            </Button>
          </>
        )}
        {(state === "COMPLETED" || state === "ABORTED") && (
          <Button
            size="sm"
            variant="ghost"
            disabled={busy}
            onClick={() =>
              window.confirm(as("as.confirmHide")) &&
              act(as("as.act.delete"), () => deleteSweep(runId), as("as.hidden")).then(onBack)
            }
          >
            {as("as.act.delete")}
          </Button>
        )}
        <Button size="sm" variant="ghost" onClick={() => setDrawer(true)} data-testid="findings-button">
          {as("as.find.button", { n: findingCount })}
        </Button>
        <button
          type="button"
          onClick={onClose}
          className="grid size-8 place-items-center rounded-lg text-fg-subtle hover:bg-muted hover:text-foreground"
          aria-label={as("as.close")}
        >
          <X className="size-4" />
        </button>
      </header>

      <RunStatusBanners
        state={state}
        status={status}
        runDeleted={runDeleted}
        connectionLost={connectionLost}
        consecutiveFailures={statusQ.consecutiveFailures}
        error={statusQ.error}
      />

      <div className="min-h-0 flex-1 overflow-y-auto">
        {status && (
          <RunStatusBand
            status={status}
            stateWord={stateWord}
            trials={data.trialsView}
            results={data.results}
            worldState={data.worldState}
            worldStateSettled={data.settled.worldState}
          />
        )}
        <RunSummary
          view={view}
          status={status ?? null}
          loading={!data.settled.trials}
          highlight={hovered ?? selected}
          onHover={setHovered}
          onPick={(id) => setSelected(id)}
        />
        {data.results && (
          <div className="px-6 pb-3">
            <button
              type="button"
              aria-expanded={outcomeOpen}
              onClick={() => setOutcomeOpen((o) => !o)}
              className="flex items-center gap-1.5 text-[13px] font-medium text-fg-muted hover:text-foreground"
              data-testid="outcome-toggle"
            >
              <ChevronRight className={`size-3.5 transition-transform ${outcomeOpen ? "rotate-90" : ""}`} />
              {as("as.out.details")}
            </button>
            {outcomeOpen && (
              <div className="pb-2 pl-5 pt-3">
                <OutcomeCard
                  results={data.results}
                  candidates={data.candidates ?? null}
                  threadId={threadId}
                  worldState={data.worldState}
                  harnessEvidence={data.evidence}
                />
              </div>
            )}
          </div>
        )}
        {state === "RUNNING" && status && (
          <RunProgress runId={runId} status={status} view={view} log={data.log.data} logError={data.log.error} />
        )}
        <div className="border-t border-line pt-4">
          <RoundList
            runId={runId}
            view={view}
            state={state}
            loading={!data.settled.cycles}
            selected={selected}
            onSelect={setSelected}
            hovered={hovered}
            onHover={setHovered}
            onSteered={() => void data.refetch.steering()}
            onRetried={() => void data.refetch.status()}
          />
        </div>
        {(state !== "RUNNING" || (status?.cycles_completed ?? 0) > 0) && (
          <LogViewer
            runId={runId}
            running={state === "RUNNING"}
            log={state === "RUNNING" ? data.log.data : undefined}
            logError={data.log.error}
          />
        )}
      </div>
      <FindingsDrawer
        open={drawer}
        onOpenChange={setDrawer}
        view={view}
        trialsView={data.trialsView}
        harnessEvidence={data.evidence}
        worldState={data.worldState}
        evidenceLoading={!data.settled.evidence && isHarnessV2(status, data.worldState)}
        loading={!data.settled.scratch}
        runId={runId}
        threadId={threadId}
        onJump={(id) => {
          setDrawer(false);
          setSelected(id);
        }}
      />
    </div>
  );
}
