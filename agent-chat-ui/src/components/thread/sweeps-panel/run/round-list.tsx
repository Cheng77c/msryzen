"use client";

/**
 * The rounds of a run as a compact list, newest first. One line per round
 * (round · tool · knob old → new · Δ count · verdict glyph); consecutive rounds
 * that moved nothing fold into one line; key events (block switches,
 * directives read, baseline, outcome) keep their own line. A round expands in
 * place into its full record. Keyboard: ↑/↓ move between lines, Enter toggles,
 * Esc collapses.
 */
import { useEffect, useRef, useState } from "react";
import {
  ArrowDownRight,
  ArrowUpRight,
  ChevronRight,
  Minus,
  TriangleAlert,
  X,
} from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { injectSteering, retryLatestDegraded } from "@/lib/sweep-api";
import type { SteeringEntry, SweepState } from "@/lib/sweep-types";
import { useAutosearchT, type AutosearchKey } from "@/i18n/autosearch";
import { formatClock } from "@/lib/time";
import { resolveTopDownDeconvTool } from "@/lib/tool-registry/roles";
import { useToolRegistrySnapshot } from "@/lib/tool-registry/useToolRegistry";
import { cn } from "@/lib/utils";
import { CycleDetail } from "./cycle-detail";
import { stopLabel } from "./format";
import {
  buildRows,
  fmtNum,
  fmtSigned,
  fmtValue,
  isQuiet,
  primaryTrial,
  type DisplayRow,
  type RoundFilter,
  type RunView,
  type StreamEvent,
  type TrialVerdict,
} from "./run-view";

type CycleEvent = Extract<StreamEvent, { kind: "cycle" }>;

const FILTERS: RoundFilter[] = ["all", "improved", "rejected", "events"];

export function RoundList({
  runId,
  view,
  state,
  loading,
  selected,
  onSelect,
  hovered,
  onHover,
  onSteered,
  onRetried,
}: {
  runId: string;
  view: RunView | null;
  state: SweepState | undefined;
  loading: boolean;
  selected: number | null;
  onSelect: (cycleId: number | null) => void;
  hovered: number | null;
  onHover: (cycleId: number | null) => void;
  onSteered: () => void;
  onRetried: () => void;
}) {
  const as = useAutosearchT();
  const [filter, setFilter] = useState<RoundFilter>("all");
  const [openFolds, setOpenFolds] = useState<Set<string>>(new Set());
  const listRef = useRef<HTMLDivElement>(null);
  const events = view?.events ?? [];
  const rows = buildRows(events, filter);
  const cycles = events.filter((e): e is CycleEvent => e.kind === "cycle");
  const latest = cycles[0];
  const canSteer = state === "RUNNING" || state === "PAUSED" || state === "INTERRUPTED";
  const canRetry = state !== "RUNNING" && latest?.status === "degraded";
  const counts: Record<RoundFilter, number> = {
    all: cycles.length,
    improved: cycles.filter((c) => c.improved).length,
    rejected: cycles.filter((c) => isQuiet(c) || c.status === "degraded").length,
    events: events.filter((e) => e.kind !== "cycle").length,
  };

  // A round picked from the chart may sit inside a folded run: show it.
  const foldOpen = (r: Extract<DisplayRow, { type: "fold" }>) =>
    openFolds.has(r.key) || (selected != null && r.rounds.some((x) => x.cycleId === selected));

  useEffect(() => {
    if (selected == null) return;
    const el = listRef.current?.querySelector<HTMLElement>(`[data-round="${selected}"]`);
    el?.scrollIntoView({ block: "nearest" });
  }, [selected]);

  // Esc closes the open round from anywhere on the page (e.g. after picking it
  // on the chart), unless a dialog or the findings drawer has the key.
  useEffect(() => {
    if (selected == null) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape" || e.defaultPrevented) return;
      if (document.querySelector('[role="dialog"]')) return;
      if (listRef.current?.contains(document.activeElement)) return; // handled by the list
      onSelect(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [selected, onSelect]);

  const onKeyDown = (e: React.KeyboardEvent) => {
    const nav = [...(listRef.current?.querySelectorAll<HTMLElement>("[data-nav]") ?? [])];
    const i = nav.indexOf(document.activeElement as HTMLElement);
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      const next = nav[Math.max(0, Math.min(nav.length - 1, i + (e.key === "ArrowDown" ? 1 : -1)))];
      next?.focus();
    } else if (e.key === "Escape" && selected != null) {
      e.preventDefault();
      const row = listRef.current?.querySelector<HTMLElement>(`[data-round="${selected}"]`);
      onSelect(null);
      row?.focus();
    }
  };

  const toggle = (id: number) => onSelect(selected === id ? null : id);

  const renderRound = (e: CycleEvent, nested = false) => (
    <RoundRow
      key={e.key}
      runId={runId}
      e={e}
      nested={nested}
      open={selected === e.cycleId}
      hovered={hovered === e.cycleId}
      onToggle={() => toggle(e.cycleId)}
      onHover={onHover}
      retry={
        canRetry && e.cycleId === latest?.cycleId ? (
          <Button
            size="sm"
            variant="outline"
            onClick={async () => {
              try {
                await retryLatestDegraded(runId);
                onRetried();
              } catch (err) {
                toast.error(as("as.actionFailed", { action: as("as.act.retry"), message: (err as Error).message }));
              }
            }}
          >
            {as("as.stream.retryCycle")}
          </Button>
        ) : null
      }
    />
  );

  return (
    <section className="flex flex-col" data-testid="round-list">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2 px-6 pb-2">
        <h2 className="text-[15px] font-semibold text-foreground">{as("as.stream.title")}</h2>
        <div className="flex rounded-lg bg-muted p-0.5" role="tablist" aria-label={as("as.filter.label")}>
          {FILTERS.map((f) => (
            <button
              key={f}
              type="button"
              role="tab"
              aria-selected={filter === f}
              onClick={() => setFilter(f)}
              className={cn(
                "rounded-md px-2.5 py-1 text-[12px] transition-colors",
                filter === f ? "bg-card font-medium text-foreground shadow-sm" : "text-fg-muted hover:text-foreground",
              )}
            >
              {as(`as.filter.${f}` as AutosearchKey)}
              <span className="ml-1 tabular-nums text-fg-subtle">{counts[f]}</span>
            </button>
          ))}
        </div>
      </div>

      {canSteer && (
        <SteerBox
          runId={runId}
          state={state!}
          history={view?.steering ?? []}
          consumed={new Set(events.filter((e) => e.kind === "steer").map((e) => (e.kind === "steer" ? `${e.ts}|${e.directive}` : "")))}
          nextCycle={(latest?.inProgress ? latest.cycleId : (latest?.cycleId ?? 0)) + 1}
          onSent={onSteered}
        />
      )}

      {loading && events.length === 0 && (
        <div className="flex flex-col gap-2 px-6 py-2" data-testid="rounds-loading">
          {[0, 1, 2, 3].map((i) => (
            <Skeleton key={i} className="h-6 w-full" />
          ))}
        </div>
      )}
      {!loading && rows.length === 0 && (
        <p className="px-6 py-3 text-[13px] text-fg-subtle">{as("as.stream.empty")}</p>
      )}
      <div ref={listRef} onKeyDown={onKeyDown} className="flex flex-col pb-2">
        {rows.map((r) => {
          if (r.type === "round") return renderRound(r.e);
          if (r.type === "event") return <EventRow key={r.key} e={r.e} />;
          const open = foldOpen(r);
          return (
            <div key={r.key}>
              <button
                type="button"
                data-nav
                aria-expanded={open}
                onClick={() =>
                  setOpenFolds((prev) => {
                    const next = new Set(prev);
                    if (next.has(r.key)) next.delete(r.key);
                    else next.add(r.key);
                    return next;
                  })
                }
                data-hovered={(hovered != null && r.rounds.some((x) => x.cycleId === hovered)) || undefined}
                className={cn(
                  "flex w-full items-center gap-2 px-6 py-1.5 text-left text-[13px] text-fg-muted outline-none hover:bg-hover focus-visible:bg-hover",
                  hovered != null && !open && r.rounds.some((x) => x.cycleId === hovered) && "bg-hover",
                )}
                data-testid="fold-row"
              >
                <ChevronRight className={cn("size-3.5 shrink-0 text-fg-subtle transition-transform", open && "rotate-90")} />
                <span>{as("as.fold.label", { from: r.from, to: r.to, n: r.rounds.length })}</span>
              </button>
              {open && r.rounds.map((x) => renderRound(x, true))}
            </div>
          );
        })}
      </div>
    </section>
  );
}

const GLYPH: Partial<Record<TrialVerdict, { Icon: typeof Minus; cls: string }>> = {
  resolved_gain: { Icon: ArrowUpRight, cls: "text-foreground" },
  suggestive_gain: { Icon: ArrowUpRight, cls: "text-fg-muted" },
  resolved_loss: { Icon: ArrowDownRight, cls: "text-fg-muted" },
  suggestive_loss: { Icon: ArrowDownRight, cls: "text-fg-subtle" },
  noise: { Icon: Minus, cls: "text-fg-subtle" },
  inert: { Icon: Minus, cls: "text-fg-subtle" },
  no_change: { Icon: Minus, cls: "text-fg-subtle" },
  confounded: { Icon: Minus, cls: "text-fg-subtle" },
  suspect_gain: { Icon: TriangleAlert, cls: "text-warning" },
  failed: { Icon: X, cls: "text-danger" },
};

function VerdictGlyph({ v }: { v: TrialVerdict }) {
  const as = useAutosearchT();
  const g = GLYPH[v];
  const label = as(`as.v.${v}` as AutosearchKey);
  if (!g) return <span className="text-[12px] text-fg-subtle">{label}</span>;
  return (
    <span className="inline-flex items-center gap-1" title={label}>
      <g.Icon className={cn("size-3.5", g.cls)} aria-hidden />
      <span className="sr-only">{label}</span>
    </span>
  );
}

function legacyVerdictLabel(as: ReturnType<typeof useAutosearchT>, v: string): string {
  const map: Record<string, AutosearchKey> = {
    confirmed: "as.verdict.confirmed",
    provisional_confirmed: "as.verdict.provisionalConfirmed",
    refuted: "as.verdict.refuted",
    provisional_refuted: "as.verdict.provisionalRefuted",
    noisy: "as.verdict.noisy",
    inconclusive: "as.verdict.inconclusive",
  };
  return map[v] ? as(map[v]) : v.replace(/_/g, " ");
}

function RoundRow({
  runId,
  e,
  nested,
  open,
  hovered,
  onToggle,
  onHover,
  retry,
}: {
  runId: string;
  e: CycleEvent;
  nested: boolean;
  open: boolean;
  hovered: boolean;
  onToggle: () => void;
  onHover: (id: number | null) => void;
  retry: React.ReactNode;
}) {
  const as = useAutosearchT();
  const t = primaryTrial(e.trials);
  const change = t?.changes.length === 1 ? t.changes[0] : null;
  const extra = e.trials.length - 1;
  const quiet = isQuiet(e);
  return (
    <div className={cn(open && "bg-surface-2")} onMouseEnter={() => onHover(e.cycleId)} onMouseLeave={() => onHover(null)}>
      <button
        type="button"
        data-nav
        data-round={e.cycleId}
        data-hovered={hovered || undefined}
        aria-expanded={open}
        onClick={onToggle}
        className={cn(
          "grid w-full grid-cols-[1rem_4.5rem_minmax(0,1fr)_auto] items-baseline gap-x-2 py-1.5 pr-6 text-left text-[13px] outline-none hover:bg-hover focus-visible:bg-hover",
          nested ? "pl-10" : "pl-6",
          hovered && !open && "bg-hover",
        )}
        data-testid={`round-${e.cycleId}`}
      >
        <ChevronRight className={cn("size-3.5 self-center text-fg-subtle transition-transform", open && "rotate-90")} />
        <span className={cn("tabular-nums", e.improved ? "font-medium text-foreground" : "text-fg-muted")}>
          {as("as.cycleN", { id: e.cycleId })}
        </span>
        <span className="flex min-w-0 items-baseline gap-2 font-mono">
          {change ? (
            <>
              <span className="shrink-0 text-fg-subtle">{change.tool}</span>
              <span className={cn("truncate", quiet ? "text-fg-muted" : "text-foreground")}>{change.param}</span>
              <span className="shrink-0 text-fg-muted">
                {fmtValue(change.from) ?? as("as.default")} → {fmtValue(change.to) ?? as("as.default")}
              </span>
            </>
          ) : t && t.changes.length > 1 ? (
            <span className="font-sans text-fg-muted">{as("as.trial.nChanges", { n: t.changes.length })}</span>
          ) : e.legacyKnob ? (
            <span className="text-fg-muted">
              {e.legacyKnob}
              {e.legacyVerdict && <span className="ml-2 font-sans">{legacyVerdictLabel(as, e.legacyVerdict)}</span>}
            </span>
          ) : e.inProgress ? (
            <span className="font-sans text-fg-subtle">{as("as.stream.planning")}</span>
          ) : e.status === "degraded" ? (
            <span className="font-sans text-warning">{as("as.stream.degraded")}</span>
          ) : null}
          {extra > 0 && <span className="shrink-0 font-sans text-[12px] text-fg-subtle">{as("as.row.more", { n: extra })}</span>}
        </span>
        <span className="flex items-baseline justify-end gap-3 tabular-nums">
          {t?.delta != null ? (
            <span className={cn("font-mono", e.improved ? "text-foreground" : "text-fg-muted")}>{fmtSigned(t.delta)}</span>
          ) : e.legacyPfm != null ? (
            <span className="font-mono text-fg-muted">{fmtNum(e.legacyPfm)}</span>
          ) : e.inProgress ? (
            <span className="text-[12px] text-fg-muted">{as("as.stream.inProgress")}</span>
          ) : null}
          <span className="w-4">{t && <VerdictGlyph v={t.verdict} />}</span>
        </span>
      </button>
      {retry && <div className={cn("pb-2", nested ? "pl-16" : "pl-12")}>{retry}</div>}
      {open && (
        <div className={cn("pb-4 pr-6 pt-1", nested ? "pl-16" : "pl-12")}>
          <CycleDetail runId={runId} cycleId={e.cycleId} trials={e.trials} inProgress={e.inProgress} />
        </div>
      )}
    </div>
  );
}

function EventRow({ e }: { e: Exclude<StreamEvent, { kind: "cycle" }> }) {
  const as = useAutosearchT();
  const snap = useToolRegistrySnapshot();
  const deconvLabel = resolveTopDownDeconvTool(snap)?.label ?? as("as.role.deconv");
  let text: React.ReactNode;
  if (e.kind === "baseline") {
    text = (
      <>
        {as("as.stream.baseline")}
        <span className="ml-2 font-mono tabular-nums text-foreground">{fmtNum(e.trial.pfm)}</span>
        {e.trial.ranTopfd && <span className="ml-2 text-fg-subtle">{as("as.stream.baselineDeconvShort", { deconv: deconvLabel })}</span>}
      </>
    );
  } else if (e.kind === "outcome") {
    text = (
      <>
        {e.stopReason ? as("as.sum.stopped", { reason: stopLabel(as, e.stopReason) }) : as("as.stream.ended")}
        {e.decision && e.decision !== "none" && (
          <span className="ml-2 text-foreground">{as(`as.decision.${e.decision}` as AutosearchKey)}</span>
        )}
      </>
    );
  } else if (e.kind === "steer") {
    text = (
      <>
        {as("as.event.steer", { n: e.cycleId })}
        <span className="ml-2 text-foreground">{e.directive}</span>
      </>
    );
  } else {
    const ev = e.event;
    if (ev.type === "switch")
      text = ev.to
        ? as(ev.outcome === "improved" ? "as.event.switchImproved" : "as.event.switchFruitless", { from: ev.from, to: ev.to })
        : as("as.event.converged");
    else if (ev.type === "revive") text = as("as.event.revive", { tool: ev.tool, after: ev.after });
    else if (ev.type === "exhausted") text = as("as.event.exhausted", { tool: ev.tool });
    else text = ev.text;
  }
  return (
    <div className="py-1.5 pl-12 pr-6 text-[13px] font-medium text-fg-muted" data-testid={`event-${e.kind}`}>
      {text}
    </div>
  );
}

function SteerBox({
  runId,
  state,
  history,
  consumed,
  nextCycle,
  onSent,
}: {
  runId: string;
  state: SweepState;
  history: SteeringEntry[];
  consumed: Set<string>;
  nextCycle: number;
  onSent: () => void;
}) {
  const as = useAutosearchT();
  const snap = useToolRegistrySnapshot();
  const deconvLabel = resolveTopDownDeconvTool(snap)?.label ?? as("as.role.deconv");
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const queued = history.filter((h) => !consumed.has(`${h.ts}|${h.directive}`));
  const send = async () => {
    const d = text.trim();
    if (!d) return;
    setBusy(true);
    try {
      await injectSteering(runId, d);
      setText("");
      onSent();
    } catch (e) {
      toast.error(as("as.actionFailed", { action: as("as.act.steer"), message: (e as Error).message }));
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="px-6 pb-3" data-testid="steer">
      <div className="flex gap-2">
        <input
          aria-label={as("as.steer.label", { n: nextCycle })}
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.nativeEvent.isComposing) void send();
          }}
          placeholder={as("as.steer.placeholderN", { n: nextCycle, deconv: deconvLabel })}
          className="h-8 min-w-0 flex-1 rounded-lg border border-line bg-card px-3 text-[13px] text-foreground outline-none placeholder:text-fg-subtle focus:border-line-strong"
        />
        <Button size="sm" variant="outline" disabled={!text.trim() || busy} onClick={() => void send()}>
          {as("as.send")}
        </Button>
      </div>
      {queued.length > 0 ? (
        <ul className="mt-1.5 flex flex-col gap-0.5 text-[12px] text-fg-muted" data-testid="steer-queued">
          {queued.slice(-3).map((h, i) => (
            <li key={`${h.ts}-${i}`}>
              <span className="mr-2 font-mono tabular-nums text-fg-subtle">{formatClock(h.ts) ?? ""}</span>
              {as(state === "RUNNING" ? "as.steer.queued" : "as.steer.queuedPaused", { n: nextCycle, text: h.directive })}
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}
