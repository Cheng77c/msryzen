"use client";

/**
 * One cycle, expanded: why this change (gap ranking and the hypothesis tested),
 * which candidates were weighed and why the others were dropped, the result of
 * every trial with its paired evidence, and what the cycle learned. Stage
 * outputs are fetched only when a cycle is opened.
 */
import { getCycleStages } from "@/lib/sweep-api";
import type { CycleStageOutput } from "@/lib/sweep-types";
import { Skeleton } from "@/components/ui/skeleton";
import type { AutosearchKey, AutosearchT } from "@/i18n/autosearch";
import { usePollingFetch } from "../hooks/use-polling-fetch";
import { useAutosearchDeconv } from "./format";
import { fmtNum, fmtValue, type TrialRow } from "./run-view";
import { PairedText, ParamDiff, ToolTag, VerdictText } from "./trial-line";

const isObj = (v: unknown): v is Record<string, unknown> =>
  typeof v === "object" && v !== null && !Array.isArray(v);
const arr = (v: unknown): unknown[] => (Array.isArray(v) ? v : []);
const str = (v: unknown): string => (v == null ? "" : String(v));

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="flex flex-col gap-2">
      <h4 className="text-[12px] font-semibold text-fg-muted">{title}</h4>
      {children}
    </section>
  );
}

export function CycleDetail({
  runId,
  cycleId,
  trials,
  inProgress,
}: {
  runId: string;
  cycleId: number;
  trials: TrialRow[];
  inProgress: boolean;
}) {
  const { as, deconvLabel } = useAutosearchDeconv();
  const { data: stages, settled } = usePollingFetch<CycleStageOutput[]>(
    () => getCycleStages(runId, cycleId),
    inProgress ? 5_000 : 600_000,
    [runId, cycleId],
  );
  if (!settled && !stages) {
    return (
      <div className="flex flex-col gap-2" data-testid="cycle-detail-loading">
        <Skeleton className="h-4 w-2/3" />
        <Skeleton className="h-4 w-1/2" />
      </div>
    );
  }
  const by = new Map((stages ?? []).map((s) => [s.stage_name, s]));
  const meta = (name: string) => (by.get(name)?.metadata ?? {}) as Record<string, unknown>;

  const gaps = arr(meta("gap").gaps).filter(isObj);
  const hyps = arr(meta("hypothesize").hypotheses).filter(isObj);
  const pool = arr(meta("acquire").pool).filter(isObj);
  const plans = arr(meta("design").plans).filter(isObj);
  const acquireNote = str(meta("acquire").acquire_note);
  const reflect = meta("reflect");
  const notes = arr(reflect.notes).filter(isObj);
  const rejected = arr(reflect.rejected_notes).filter(isObj);
  const legacyResults = arr(meta("execute").results).filter(isObj);
  const degraded = (stages ?? []).filter((s) => s.fallback_used || isObj(s.metadata) && s.metadata.failed_stage);
  const done = new Set((stages ?? []).map((s) => s.stage_name));
  const order = ["gap", "hypothesize", "design", "acquire", "execute", "reflect"];

  return (
    <div className="flex flex-col gap-5 text-[13px]" data-testid={`cycle-detail-${cycleId}`}>
      {inProgress && (
        <p className="text-fg-muted" data-testid="stage-progress">
          {order.map((st, i) => {
            const isDone = done.has(st);
            const isNow = !isDone && (i === 0 || done.has(order[i - 1]));
            return (
              <span key={st}>
                {i > 0 && <span className="px-1.5 text-fg-subtle">→</span>}
                <span className={isNow ? "font-semibold text-foreground" : isDone ? "text-fg-muted" : "text-fg-subtle"}>
                  {as(`as.stage.${st}` as AutosearchKey)}
                </span>
              </span>
            );
          })}
        </p>
      )}

      {degraded.map((s) => (
        <p key={s.stage_name} className="text-warning">
          {as("as.detail.fallback", {
            stage: as(`as.stage.${s.stage_name}` as AutosearchKey),
            reason: s.fallback_reason ?? str((s.metadata as Record<string, unknown>).error) ?? "",
          })}
        </p>
      ))}

      {(gaps.length > 0 || hyps.length > 0) && (
        <Section title={as("as.detail.why")}>
          {gaps.length > 0 && (
            <ol className="flex flex-col gap-1">
              {gaps.map((g, i) => (
                <li key={i} className="flex gap-2">
                  <span className="shrink-0 font-mono text-foreground">{str(g.name ?? g.area)}</span>
                  <span className="text-fg-muted">{str(g.rationale ?? g.observation)}</span>
                </li>
              ))}
            </ol>
          )}
          {hyps.slice(0, 1).map((h, i) => (
            <div key={i} className="flex flex-col gap-1 pt-1">
              <span className="text-foreground">{str(h.claim)}</span>
              {h.mechanism != null && <span className="text-fg-muted">{str(h.mechanism)}</span>}
              <span className="text-[12px] text-fg-subtle">
                {as("as.detail.expect", {
                  dir: as(h.expected_direction === "down" ? "as.detail.down" : "as.detail.up"),
                  pct: str(h.expected_pct),
                  conf: typeof h.confidence === "number" ? Math.round(h.confidence * 100) : str(h.confidence),
                })}
              </span>
              {h.falsifier != null && (
                <span className="text-[12px] text-fg-subtle">{as("as.detail.falsifier", { text: str(h.falsifier) })}</span>
              )}
            </div>
          ))}
        </Section>
      )}

      {(pool.length > 0 || plans.length > 0) && (
        <Section title={as("as.detail.pool")}>
          {pool.length > 0 ? (
            <ul className="flex flex-col gap-1.5">
              {pool.map((c, i) => (
                <li key={i} className="grid grid-cols-[4.5rem_1fr] gap-x-3">
                  <span className={c.status === "selected" ? "font-semibold text-foreground" : "text-fg-subtle"}>
                    {poolStatus(as, str(c.status))}
                  </span>
                  <span className="flex min-w-0 flex-col">
                    <span className="font-mono text-foreground">
                      {Object.entries(isObj(c.changes) ? c.changes : {})
                        .map(([k, v]) => `${k} = ${fmtValue(v) ?? as("as.default")}`)
                        .join("，")}
                      <span className="ml-2 font-sans text-[12px] text-fg-subtle">
                        {as(c.source === "llm" ? "as.pool.llm" : "as.pool.classic")}
                      </span>
                    </span>
                    {c.reason != null && <span className="text-[12px] text-fg-muted">{str(c.reason)}</span>}
                  </span>
                </li>
              ))}
            </ul>
          ) : (
            <ul className="flex flex-col gap-1.5">
              {plans.map((p, i) => (
                <li key={i} className="flex flex-col">
                  <span className="font-mono text-foreground">
                    {Object.entries(isObj(p.params) ? p.params : isObj(p.changes) ? p.changes : {})
                      .map(([k, v]) => `${k} = ${fmtValue(v)}`)
                      .join("，")}
                  </span>
                  {p.justification != null && <span className="text-[12px] text-fg-muted">{str(p.justification)}</span>}
                </li>
              ))}
              {acquireNote && <li className="text-[12px] text-fg-subtle">{acquireNote}</li>}
            </ul>
          )}
        </Section>
      )}

      {(trials.length > 0 || legacyResults.length > 0) && (
        <Section title={as("as.detail.result")}>
          {trials.map((t) => (
            <div key={t.trialId} className="flex flex-col gap-1.5" data-testid="trial-result">
              <ParamDiff changes={t.changes} />
              <div className="flex flex-wrap items-baseline gap-x-4 gap-y-1">
                <span className="font-mono text-foreground">
                  {fmtNum(t.parentPfm)} → {fmtNum(t.pfm)}
                </span>
                <PairedText t={t} />
                <VerdictText verdict={t.verdict} />
              </div>
              <div className="flex flex-wrap gap-x-4 gap-y-0.5 text-[12px] text-fg-subtle">
                {t.effectiveFdr != null && <span>{as("as.detail.effFdr", { v: (t.effectiveFdr * 100).toFixed(2) })}</span>}
                {t.decoyHits != null && <span>{as("as.decoys", { count: t.decoyHits })}</span>}
                {t.pfmStd > 0 && <span>{as("as.detail.band", { v: fmtNum(Math.round(t.pfmStd * 10) / 10) })}</span>}
                {t.costSeconds > 0 && <span>{as("as.dur.min", { m: Math.max(1, Math.round(t.costSeconds / 60)) })}</span>}
                {t.reusedTopfd && <span>{as("as.trial.reused")}</span>}
                {t.ranTopfd && <span>{as("as.trial.ranDeconv", { deconv: deconvLabel })}</span>}
                {t.isIncumbent && <span className="text-foreground">{as("as.trial.incumbent")}</span>}
              </div>
              {t.verdict === "suspect_gain" && <span className="text-[12px] text-warning">{as("as.trial.suspectWhy")}</span>}
              {t.verdict === "inert" && <span className="text-[12px] text-fg-subtle">{as("as.trial.inertWhy", { deconv: deconvLabel })}</span>}
              {t.verdict === "failed" && t.note && <span className="text-[12px] text-danger">{t.note}</span>}
            </div>
          ))}
          {trials.length === 0 &&
            legacyResults.map((r, i) => (
              <div key={i} className="flex flex-wrap items-baseline gap-3">
                <span className="font-mono text-foreground">{fmtNum(r.proteoform_pass_count as number | null)}</span>
                <span className="font-mono text-[12px] text-fg-muted">
                  {Object.entries(isObj(r.params) ? r.params : {})
                    .filter(([k]) => !k.startsWith("_"))
                    .map(([k, v]) => `${k}=${fmtValue(v)}`)
                    .join("  ")}
                </span>
              </div>
            ))}
        </Section>
      )}

      {(notes.length > 0 || rejected.length > 0) && (
        <Section title={as("as.detail.learned")}>
          <ul className="flex flex-col gap-1.5">
            {notes.map((n, i) => (
              <li key={i} className="flex gap-2">
                <span className="w-14 shrink-0 text-[12px] text-fg-subtle">
                  {as(`as.note.${str(n.section)}` as AutosearchKey)}
                </span>
                {n.tool != null && <ToolTag tool={str(n.tool)} />}
                <span className="text-foreground">{str(n.content)}</span>
              </li>
            ))}
          </ul>
          {rejected.length > 0 && (
            <details className="text-[12px] text-fg-subtle">
              <summary className="cursor-pointer">{as("as.detail.rejected", { n: rejected.length })}</summary>
              <ul className="mt-1 flex flex-col gap-1">
                {rejected.map((r, i) => (
                  <li key={i}>{str(r.note)}</li>
                ))}
              </ul>
            </details>
          )}
        </Section>
      )}

      {stages && stages.length === 0 && !inProgress && (
        <p className="text-fg-subtle">{as("as.detail.none")}</p>
      )}
    </div>
  );
}

function poolStatus(as: AutosearchT, s: string): string {
  const known = ["selected", "pending", "duplicate", "noop", "invalid", "inactive", "spent"];
  return known.includes(s) ? as(`as.pool.${s}` as AutosearchKey) : s;
}
