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
import { useT } from "@/i18n";
import { useAutosearchT, type AutosearchKey } from "@/i18n/autosearch";
import { FindingsDrawer } from "./findings-drawer";
import { LogViewer } from "./log-viewer";
import { OutcomeCard } from "./outcome-card";
import { RoundList } from "./round-list";
import { RunSummary } from "./run-summary";
import { RunProgress } from "./run-progress";
import { RunStatusBand } from "./run-status";
import { useRunData } from "./use-run-data";

export function RunDetail({
  runId,
  onBack,
  onClose,
}: {
  runId: string;
  onBack: () => void;
  onClose: () => void;
}) {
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
  const findingCount = view?.findings.length ?? 0;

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

  const modeLabel = status?.mode ? as(`as.mode.${status.mode}` as AutosearchKey) : null;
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
        <div className="min-w-0">
          <div className="truncate font-mono text-[13px] text-foreground">{runId}</div>
          {modeLabel && <div className="truncate text-[12px] text-fg-subtle">{modeLabel}</div>}
        </div>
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
          {t("sweep.banner.connectionLost", { count: statusQ.consecutiveFailures })}
        </p>
      )}
      {statusQ.error && !status && !connectionLost && (
        <p className="border-b border-line px-6 py-2 text-[13px] text-danger">
          {as("as.loadFailed", { message: statusQ.error.message })}
        </p>
      )}

      <div className="min-h-0 flex-1 overflow-y-auto">
        {status && <RunStatusBand status={status} stateWord={stateWord} trials={data.trialsView} results={data.results} />}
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
                <OutcomeCard results={data.results} candidates={data.candidates ?? null} threadId={threadId} />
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
