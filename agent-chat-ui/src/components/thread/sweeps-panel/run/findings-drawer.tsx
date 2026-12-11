"use client";

/**
 * Findings of a run, kept out of the round list: a side drawer opened from the
 * header's "Findings N" button. Groups: high leverage / pitfalls / refuted;
 * each finding links back to the round it came from. They stay with this run.
 * Measured single-knob effects and the mass-shift evidence follow.
 */
import { useState } from "react";
import { Skeleton } from "@/components/ui/skeleton";
import { Sheet, SheetContent, SheetDescription, SheetTitle } from "@/components/ui/sheet";
import type { HarnessEvidenceResponse, TrialsView, WorldStateSnapshot } from "@/lib/sweep-types";
import { useAutosearchT, type AutosearchKey } from "@/i18n/autosearch";
import { useSettingsMemoryT } from "@/i18n/settings-memory";
import { cn } from "@/lib/utils";
import { EvidenceLedgerPanel } from "./EvidenceLedgerPanel";
import { resolveFacetedEvidence } from "./harness-helpers";
import { SaveFindingMemoryDialog } from "./SaveFindingMemoryDialog";
import { fmtP, fmtSigned, fmtValue, type Finding, type RunView } from "./run-view";

const FINDING_GROUPS = ["high_leverage", "pitfalls", "not_a_lever"] as const;
type Group = (typeof FINDING_GROUPS)[number];

export function FindingsDrawer({
  open,
  onOpenChange,
  view,
  trialsView,
  harnessEvidence,
  worldState,
  evidenceLoading,
  loading,
  onJump,
  runId,
  threadId,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  view: RunView | null;
  trialsView: TrialsView | null | undefined;
  harnessEvidence?: HarnessEvidenceResponse | null;
  worldState?: WorldStateSnapshot | null;
  evidenceLoading?: boolean;
  loading: boolean;
  /** close the drawer and open this round in the list */
  onJump: (cycleId: number) => void;
  /** run and conversation the "save to memory" action writes against */
  runId?: string;
  threadId?: string | null;
}) {
  const as = useAutosearchT();
  const [saved, setSaved] = useState<ReadonlySet<string>>(new Set());
  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent side="right" className="w-[min(30rem,100vw)] gap-0 overflow-y-auto p-0 sm:max-w-none">
        <div className="px-6 pb-2 pt-5">
          <SheetTitle className="text-[15px]">{as("as.find.title")}</SheetTitle>
          <SheetDescription className="mt-1 text-[12px] text-fg-muted">{as("as.find.desc")}</SheetDescription>
        </div>
        <FindingsBody
          view={view}
          trialsView={trialsView}
          harnessEvidence={harnessEvidence}
          worldState={worldState}
          evidenceLoading={evidenceLoading}
          loading={loading}
          onJump={onJump}
          runId={runId}
          threadId={threadId}
          saved={saved}
          onSaved={(id) => setSaved((prev) => new Set(prev).add(id))}
        />
      </SheetContent>
    </Sheet>
  );
}

type FacetedEvidenceSectionProps = {
  harnessEvidence?: HarnessEvidenceResponse | null;
  worldState?: WorldStateSnapshot | null;
  trialsView: TrialsView | null | undefined;
  evidenceLoading?: boolean;
};

function FacetedEvidenceSection(props: FacetedEvidenceSectionProps) {
  const { harnessEvidence, worldState, trialsView, evidenceLoading = false } = props;
  const resolved = resolveFacetedEvidence(harnessEvidence, worldState, trialsView?.evidence, evidenceLoading);
  if (!resolved.show) return null;
  return (
    <EvidenceLedgerPanel
      records={resolved.records}
      countsByKind={resolved.countsByKind}
      loading={evidenceLoading}
    />
  );
}

type FindingsBodyProps = {
  view: RunView | null;
  trialsView: TrialsView | null | undefined;
  harnessEvidence?: HarnessEvidenceResponse | null;
  worldState?: WorldStateSnapshot | null;
  evidenceLoading?: boolean;
  loading: boolean;
  onJump: (cycleId: number) => void;
  runId?: string;
  threadId?: string | null;
  /** entry ids already saved; kept by the drawer so it survives closing (local when omitted) */
  saved?: ReadonlySet<string>;
  onSaved?: (entryId: string) => void;
};

/** The drawer's content; rendered on its own in tests. */
export function FindingsBody(props: FindingsBodyProps) {
  const {
    view,
    trialsView,
    harnessEvidence,
    worldState,
    evidenceLoading,
    loading,
    onJump,
    runId,
    threadId = null,
    saved,
    onSaved,
  } = props;
  const as = useAutosearchT();
  const [tab, setTab] = useState<Group>("high_leverage");
  const [localSaved, setLocalSaved] = useState<ReadonlySet<string>>(new Set());
  const [saving, setSaving] = useState<Finding | null>(null);
  const savedIds = saved ?? localSaved;

  const findings = view?.findings ?? [];
  const counts = Object.fromEntries(
    FINDING_GROUPS.map((g) => [g, findings.filter((f) => f.section === g).length]),
  ) as Record<Group, number>;
  const shown = findings.filter((f) => f.section === tab);
  const effects = trialsView?.effects ?? [];
  const ev = trialsView?.evidence ?? {};
  const ptm = Array.isArray(ev.ptm_candidates) ? (ev.ptm_candidates as unknown[]).map(String) : [];
  const shiftText = typeof ev.shift_evidence === "string" ? ev.shift_evidence.replace(/\*\*/g, "") : "";

  return (
    <div className="flex flex-col gap-6 px-6 pb-8 pt-3" data-testid="findings">
      <section className="flex flex-col gap-3">
        <div className="flex rounded-lg bg-muted p-0.5" role="tablist" aria-label={as("as.find.title")}>
          {FINDING_GROUPS.map((g) => (
            <button
              key={g}
              type="button"
              role="tab"
              aria-selected={tab === g}
              onClick={() => setTab(g)}
              className={cn(
                "flex-1 rounded-md px-2 py-1 text-[12px] transition-colors",
                tab === g ? "bg-card font-medium text-foreground shadow-sm" : "text-fg-muted hover:text-foreground",
              )}
            >
              {as(`as.group.${g}` as AutosearchKey)}
              <span className="ml-1 tabular-nums text-fg-subtle">{counts[g]}</span>
            </button>
          ))}
        </div>
        {loading && findings.length === 0 ? (
          <Skeleton className="h-16 w-full" />
        ) : shown.length === 0 ? (
          <p className="text-[13px] text-fg-subtle">{as("as.find.empty")}</p>
        ) : (
          <ul className="flex flex-col gap-4" data-testid="finding-list">
            {shown.map((f) => (
              <li key={f.entryId} className="flex flex-col gap-1" data-testid="finding">
                <p className="text-[13px] leading-relaxed text-foreground">{f.body}</p>
                <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[12px] text-fg-subtle">
                  <button
                    type="button"
                    onClick={() => onJump(f.cycleId)}
                    className="text-fg-muted underline-offset-2 hover:text-foreground hover:underline"
                  >
                    {as("as.cycleN", { id: f.cycleId })}
                  </button>
                  <span className="font-mono">{f.tool}</span>
                  {runId && (
                    <SaveAction
                      saved={savedIds.has(f.entryId)}
                      enabled={Boolean(threadId)}
                      onClick={() => setSaving(f)}
                    />
                  )}
                </div>
              </li>
            ))}
          </ul>
        )}
      </section>

      {effects.length > 0 && (
        <section className="flex flex-col gap-2" data-testid="effects">
          <h3 className="text-[13px] font-semibold text-foreground">{as("as.find.effects")}</h3>
          <ul className="flex flex-col gap-2.5">
            {effects.map((e) => (
              <li key={e.knob} className="flex flex-col gap-0.5 text-[13px]">
                <span className="font-mono text-foreground">{e.knob}</span>
                {e.observations.slice(0, 3).map((o, i) => (
                  <span key={i} className="flex flex-wrap gap-x-3 font-mono text-[12px] tabular-nums text-fg-muted">
                    <span>
                      {effectValue(o.from, as)} → {effectValue(o.to, as)}
                    </span>
                    <span className="text-foreground">{fmtSigned(o.delta)}</span>
                    {o.p != null && <span>p={fmtP(o.p)}</span>}
                    <span className="font-sans">{as(o.resolved ? "as.find.resolved" : "as.find.unresolved")}</span>
                  </span>
                ))}
                {e.interaction && <span className="text-[12px] text-warning">{as("as.find.interaction")}</span>}
              </li>
            ))}
          </ul>
          <p className="text-[12px] text-fg-subtle">{as("as.find.effectsHint")}</p>
        </section>
      )}

      {(ptm.length > 0 || shiftText) && (
        <section className="flex flex-col gap-2" data-testid="shift-evidence">
          <h3 className="text-[13px] font-semibold text-foreground">{as("as.find.shift")}</h3>
          {ptm.length > 0 && <p className="text-[13px] text-foreground">{as("as.find.ptmSuggest", { list: ptm.join(" + ") })}</p>}
          {shiftText && <p className="text-[12px] leading-relaxed text-fg-muted">{shiftText}</p>}
        </section>
      )}

      <FacetedEvidenceSection
        harnessEvidence={harnessEvidence}
        worldState={worldState}
        trialsView={trialsView}
        evidenceLoading={evidenceLoading}
      />

      {saving && runId && (
        <SaveFindingMemoryDialog
          finding={saving}
          runId={runId}
          threadId={threadId}
          metrics={findingMetrics(view)}
          onClose={() => setSaving(null)}
          onSaved={() => {
            setLocalSaved((prev) => new Set(prev).add(saving.entryId));
            onSaved?.(saving.entryId);
            setSaving(null);
          }}
        />
      )}
    </div>
  );
}

function SaveAction({ saved, enabled, onClick }: { saved: boolean; enabled: boolean; onClick: () => void }) {
  const as = useAutosearchT();
  const ts = useSettingsMemoryT();
  if (saved) {
    return (
      <span className="text-success" data-testid="finding-saved">
        {as("as.save.saved")}
      </span>
    );
  }
  return (
    <>
      <button
        type="button"
        disabled={!enabled}
        onClick={onClick}
        className="text-fg-muted underline-offset-2 hover:text-foreground hover:underline disabled:cursor-not-allowed disabled:opacity-50 disabled:no-underline"
      >
        {as("as.save.button")}
      </button>
      {!enabled && <span data-testid="save-memory-hint">{ts("memory.save.noThread")}</span>}
    </>
  );
}

/** Constraint line saved with a finding; only claimed when the run's verdict is known. */
function findingMetrics(view: RunView | null): string | null {
  const sm = view?.summary;
  const decision = sm?.headline.decision;
  if (!sm?.engine3 || !decision) return null;
  return `1% FDR, validation=${sm.headline.selectionHalf ? "holdout" : "none"}, decision=${decision}`;
}

/** The backend writes a default as "10 (default)"; show it in the page's language. */
function effectValue(v: unknown, as: ReturnType<typeof useAutosearchT>): string {
  const s = fmtValue(v);
  if (s == null) return as("as.default");
  const m = /^(.*) \(default\)$/.exec(s);
  return m ? as("as.defaultValue", { v: m[1] }) : s;
}
