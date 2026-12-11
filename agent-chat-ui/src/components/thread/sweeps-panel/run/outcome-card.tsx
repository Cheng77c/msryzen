"use client";

/**
 * The run's conclusion once it has finalized: what was adopted, the held-out
 * check that decided it, the full-data count of the adopted configuration, the
 * adopted parameters per tool, candidate modifications and that search's
 * diagnostics. The selection-half maximum is never presented as the result.
 */
import { useState } from "react";
import { useAutosearchT, type AutosearchKey } from "@/i18n/autosearch";
import { useSettingsPresetsT } from "@/i18n/settings-presets";
import { IssuePresetDialog } from "@/components/settings/presets/IssuePresetDialog";
import type {
  CandidateModifications,
  HarnessEvidenceResponse,
  SweepResults,
  ToolConfig,
  WorldStateSnapshot,
} from "@/lib/sweep-types";
import { resolveTopDownSearchTool } from "@/lib/tool-registry/roles";
import { useToolRegistrySnapshot } from "@/lib/tool-registry/useToolRegistry";
import { ElitesSummaryCard } from "./ElitesSummaryCard";
import { EvidenceLedgerPanel } from "./EvidenceLedgerPanel";
import { resolveOutcomeHarnessView } from "./harness-helpers";
import { fmtNum, fmtP, fmtValue, toolOrder } from "./run-view";
import { ToolTag } from "./trial-line";

const DIAGS = [
  "effective_fdr",
  "decoy_hits",
  "pfm_std",
  "unique_proteins_pass",
  "avg_proteoforms_per_protein",
  "proteoform_total",
  "proteoform_mass_error_mean_ppm",
  "precursor_correction_mean_ppm",
  "proteoform_unmod_ratio",
  "proteoform_multi_mod_ratio",
];

function configGroups(r: SweepResults, fallbackTool: string): [string, Record<string, unknown>][] {
  const pick = (c?: ToolConfig | null) =>
    c && Object.keys(c).length > 0 ? Object.entries(c).sort(([a], [b]) => toolOrder(a, b)) : null;
  return pick(r.adopted_config) ?? pick(r.best_config) ?? (Object.keys(r.best_params ?? {}).length ? [[fallbackTool, r.best_params]] : []);
}

/** Chinese explanation of the adoption decision from its structured fields. */
function decisionWhy(as: ReturnType<typeof useAutosearchT>, r: SweepResults): string | null {
  const v = r.verification;
  if (!v) return null;
  const hp = v.heldout_paired;
  if (v.decision === "tuned" && v.adopted_by === "annotation") {
    const ann = v.heldout_annotation_paired;
    const gain = ann?.delta ?? ann?.gained ?? null;
    if (gain != null && ann?.p_gain != null) {
      return as("as.live.best.adoptedAnnotation", { n: gain, p: fmtP(ann.p_gain) });
    }
    return as("as.live.best.adoptedAnnotationNoP");
  }
  if (v.decision === "tuned" && hp) return as("as.out.whyTuned", { g: hp.gained, l: hp.lost, p: fmtP(hp.p_gain) });
  if (v.decision !== "default") return v.reason ?? null;
  if (v.suspect) return as("as.out.whySuspect");
  if (v.reason?.startsWith("baseline") && v.reason.includes("depth gate")) return as("as.out.whyDepth");
  if (v.reason?.includes("no configuration beat")) return as("as.out.whyNoWinner");
  if (v.reason?.includes("selection bias")) return as("as.out.whyBias");
  const ann = v.heldout_annotation_paired;
  if (v.reason?.includes("annotation gain not resolved") && ann)
    return as("as.out.whyAnnotationUnresolved", {
      g: ann.gained ?? 0,
      l: ann.lost ?? 0,
      p: fmtP(ann.p_gain),
      gate: fmtP(v.adopt_annotation_p),
    });
  if (v.reason?.includes("not resolved") && hp)
    return as("as.out.whyUnresolved", { g: hp.gained, l: hp.lost, p: fmtP(hp.p_gain), gate: fmtP(v.adopt_p) });
  if (v.reason?.includes("verification search failed")) return as("as.out.whyFailed");
  return v.reason ?? null;
}

type OutcomeHarnessSectionProps = {
  results: SweepResults;
  worldState?: WorldStateSnapshot | null;
  harnessEvidence?: HarnessEvidenceResponse | null;
};

function OutcomeHarnessSection(props: OutcomeHarnessSectionProps) {
  const { results, worldState, harnessEvidence } = props;
  const view = resolveOutcomeHarnessView(results, worldState, harnessEvidence);
  if (!view.showElites && !view.showEvidence) return null;
  return (
    <div className="flex flex-col gap-3">
      {view.showElites && (
        <ElitesSummaryCard
          archive={view.archive}
          metricDimensions={view.dims}
          incumbentId={view.incumbentId}
        />
      )}
      {view.showEvidence && (
        <EvidenceLedgerPanel records={view.records} countsByKind={view.countsByKind} compact />
      )}
    </div>
  );
}

type OutcomeCardProps = {
  results: SweepResults;
  candidates: CandidateModifications | null;
  threadId?: string | null;
  worldState?: WorldStateSnapshot | null;
  harnessEvidence?: HarnessEvidenceResponse | null;
};

export function OutcomeCard(props: OutcomeCardProps) {
  const { results, candidates, threadId, worldState, harnessEvidence } = props;
  const as = useAutosearchT();
  const tp = useSettingsPresetsT();
  const snap = useToolRegistrySnapshot();
  const [issuing, setIssuing] = useState(false);
  const v = results.verification;
  const legacy = results.final === undefined && !v;
  const full = legacy
    ? (results.best_metric_values?.proteoform_pass_count ?? null)
    : (results.final?.pfm ?? v?.final_full_pfm ?? null);
  const diag = (legacy ? results.diagnostic_metrics_best : results.final?.diagnostics) ?? {};
  const fallbackTool = resolveTopDownSearchTool(snap)?.id ?? (results.mode && results.mode !== "joint" ? results.mode : "search");
  const groups = configGroups(results, fallbackTool);
  const mods = [...(candidates?.candidate_modifications ?? [])].sort((a, b) => b[1] - a[1]).slice(0, 8);
  const recovered = Object.entries(candidates?.recovered ?? {}).sort((a, b) => b[1] - a[1]);
  const why = decisionWhy(as, results);

  return (
    <section className="flex flex-col gap-4" data-testid="outcome">
      <div>
        <h3 className="text-[15px] font-semibold text-foreground">{as("as.out.title")}</h3>
        {v && (
          <p className="mt-1 text-[13px] font-medium text-foreground" data-testid="decision">
            {as(`as.decision.${v.decision}` as AutosearchKey)}
          </p>
        )}
        {why && <p className="mt-0.5 text-[13px] text-fg-muted">{why}</p>}
        {/* Only the backend's own verdict decides; the six conditions are not re-checked here. */}
        {results.preset_eligible === true && (
          <button
            type="button"
            data-testid="preset-issue-open"
            onClick={() => setIssuing(true)}
            className="mt-2 rounded-md border border-border px-2.5 py-1 text-[13px] font-medium text-foreground hover:bg-hover"
          >
            {tp("presets.as.issue")}
          </button>
        )}
        {results.preset_eligible === false && results.preset_ineligible_reason && (
          <p data-testid="preset-ineligible-reason" className="mt-1 text-[12px] text-fg-subtle">
            {tp("presets.as.ineligible", { reason: results.preset_ineligible_reason })}
          </p>
        )}
      </div>
      {issuing && results.preset_eligible === true && (
        <IssuePresetDialog runId={results.run_id} threadId={threadId} onClose={() => setIssuing(false)} />
      )}

      <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-[13px]">
        {full != null && (
          <>
            <dt className="text-fg-muted">{legacy ? as("as.out.best") : as("as.out.full")}</dt>
            <dd className="font-mono tabular-nums text-foreground">{fmtNum(full)}</dd>
          </>
        )}
        {v?.baseline_selection != null && v.incumbent_selection != null && (
          <>
            <dt className="text-fg-muted">{as("as.selectionHalf")}</dt>
            <dd className="font-mono tabular-nums text-foreground">
              {fmtNum(v.baseline_selection)} → {fmtNum(v.incumbent_selection)}
            </dd>
          </>
        )}
        {v?.baseline_heldout != null && v.incumbent_heldout != null && (
          <>
            <dt className="text-fg-muted">{as("as.heldoutHalf")}</dt>
            <dd className="font-mono tabular-nums text-foreground">
              {fmtNum(v.baseline_heldout)} → {fmtNum(v.incumbent_heldout)}
              {v.heldout_paired && (
                <span className="ml-2 text-fg-muted">
                  {as("as.v.pairedOne", { gained: v.heldout_paired.gained, lost: v.heldout_paired.lost, p: fmtP(v.heldout_paired.p_gain) })}
                </span>
              )}
            </dd>
          </>
        )}
        {!legacy && results.final?.pfm == null && (
          <>
            <dt className="text-fg-muted">{as("as.out.full")}</dt>
            <dd className="text-fg-subtle">{as("as.out.noFull")}</dd>
          </>
        )}
      </dl>

      {groups.length > 0 && (
        <div className="flex flex-col gap-1.5">
          <h4 className="text-[12px] font-semibold text-fg-muted">
            {results.adopted_config ? as("as.adoptedConfig") : as("as.bestConfig")}
          </h4>
          {groups.map(([tool, params]) => (
            <div key={tool} className="flex items-baseline gap-2 font-mono text-[13px]">
              <ToolTag tool={tool} />
              <span className="min-w-0 text-foreground">
                {Object.keys(params).length === 0
                  ? <span className="font-sans text-fg-subtle">{as("as.toolDefaults")}</span>
                  : Object.entries(params).map(([k, val]) => `${k}=${fmtValue(val)}`).join("  ")}
              </span>
            </div>
          ))}
          <p className="text-[12px] text-fg-subtle">{as("as.fdrLocked")}</p>
        </div>
      )}

      {(mods.length > 0 || recovered.length > 0) && (
        <div className="flex flex-col gap-1.5">
          <h4 className="text-[12px] font-semibold text-fg-muted">{as("as.candidateMods")}</h4>
          {recovered.length > 0 && (
            <p className="text-[13px] text-fg-muted">
              {as("as.recovered")} {recovered.map(([n, c]) => `${n} ×${c}`).join("，")}
            </p>
          )}
          {mods.length > 0 && (
            <p className="font-mono text-[13px] text-foreground">
              {mods.map(([m, s]) => `${m >= 0 ? "+" : "−"}${Math.abs(m).toFixed(1)} ×${s}`).join("   ")}
            </p>
          )}
          {mods.length > 0 && <p className="text-[12px] text-fg-subtle">{as("as.candidateModsHint")}</p>}
        </div>
      )}

      {DIAGS.some((k) => diag[k] != null) && (
        <div className="flex flex-col gap-1.5">
          <h4 className="text-[12px] font-semibold text-fg-muted">{as("as.diagnostics")}</h4>
          <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-0.5 text-[13px]">
            {DIAGS.filter((k) => diag[k] != null).map((k) => (
              <div key={k} className="contents">
                <dt className="text-fg-muted">{as(`as.diag.${k}` as AutosearchKey)}</dt>
                <dd className="font-mono tabular-nums text-foreground">{fmtNum(diag[k])}</dd>
              </div>
            ))}
          </dl>
        </div>
      )}

      <OutcomeHarnessSection
        results={results}
        worldState={worldState}
        harnessEvidence={harnessEvidence}
      />
    </section>
  );
}
