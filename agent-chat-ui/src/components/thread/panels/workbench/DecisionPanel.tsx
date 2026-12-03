// A run with a sample manifest that stopped on a partial failure waits for a decision (P3-D2).
// The strip under the graph's header lists the failed samples with the reason the tool gave and
// offers the two ways on: run only the failed shards again, or leave the failed samples out and
// continue. The backend holds every rule (all failed samples must be excluded, a decision made
// elsewhere is refused); this only shows what it offered and what it answered.
//
// Every answer is checked against the run and pass it was asked for before it is shown, and the
// strip is re-mounted for a new pass (the parent keys it), so a late answer of an earlier pass
// cannot draw over a later one.
"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";

import { useDecisionT, type WorkbenchDecisionKey } from "@/i18n/workbench-decision";
import type { GraphPanel } from "@/lib/graph-doc";
import {
  decisionLanded,
  failedSamples,
  runGraphExclusion,
  failureCountOf,
  failureCounts,
  fetchDecision,
  postDecision,
  type DecisionAction,
  type ExcludeDeps,
  type ExclusionRemedyInfo,
  type DecisionPostResult,
  type DecisionView,
  type ManifestRef,
} from "@/lib/run-decision";

const ERROR_KEY: Record<string, WorkbenchDecisionKey> = {
  DECISION_ALREADY_TAKEN: "wbDec.err.taken",
  DECISION_NOT_PENDING: "wbDec.err.notPending",
  DECISION_INCOMPLETE: "wbDec.err.incomplete",
  DECISION_EMPTY: "wbDec.err.empty",
  DECISION_INVALID: "wbDec.err.invalid",
  NETWORK: "wbDec.err.network",
};

function VerifyChecksBlock({
  offer,
  t,
}: {
  offer: NonNullable<DecisionView["offered"]>;
  t: ReturnType<typeof useDecisionT>;
}) {
  if (offer.kind !== "verify" || !offer.failed_checks?.length) return null;
  return (
    <div className="wb-decision__verify" data-testid="wb-decision-verify-checks">
      <p className="wb-decision__note">
        {t("wbDec.verifyLead", { step: offer.step_id ?? "", count: offer.failed_checks.length })}
      </p>
      <ul className="wb-decision__excl">
        {offer.failed_checks.map((chk, idx) => (
          <li key={`${chk.id ?? "chk"}-${idx}`}>
            <strong>{chk.id ?? chk.type ?? "check"}</strong>: {chk.reason ?? t("wbDec.noReason")}
          </li>
        ))}
      </ul>
    </div>
  );
}

function AcceptActionBlock({
  canAccept,
  disabled,
  reason,
  onReasonChange,
  onAccept,
  t,
}: {
  canAccept: boolean;
  disabled: boolean;
  reason: string;
  onReasonChange: (v: string) => void;
  onAccept: () => void;
  t: ReturnType<typeof useDecisionT>;
}) {
  if (!canAccept) return null;
  return (
    <div className="wb-decision__act">
      <button type="button" className="wb-decision__btn" data-testid="wb-decision-accept" disabled={disabled} onClick={onAccept}>
        {t("wbDec.accept")}
      </button>
      <input
        type="text"
        className="wb-decision__reason"
        data-testid="wb-decision-reason"
        value={reason}
        disabled={disabled}
        aria-label={t("wbDec.acceptReasonLabel")}
        placeholder={t("wbDec.acceptReasonPlaceholder")}
        onChange={(e) => onReasonChange(e.target.value)}
      />
      <span className="wb-decision__hint">{t("wbDec.acceptHint")}</span>
    </div>
  );
}

function FailureTable({
  offer,
  counts,
  labelOf,
  t,
}: {
  offer: NonNullable<DecisionView["offered"]>;
  counts: ReadonlyMap<string, number>;
  labelOf: (stepId: string) => string;
  t: ReturnType<typeof useDecisionT>;
}) {
  return (
    <table className="wb-decision__table" data-testid="wb-decision-failures">
      <thead>
        <tr>
          <th>{t("wbDec.col.sample")}</th>
          <th>{t("wbDec.col.step")}</th>
          <th>{t("wbDec.col.reason")}</th>
        </tr>
      </thead>
      <tbody>
        {offer.failed.map((f, i) => {
          const n = failureCountOf(counts, f);
          return (
            <tr key={`${f.step_id}:${f.sample_key ?? i}`} data-testid="wb-decision-row" data-sample={f.sample_key ?? ""}>
              <td className="wb-decision__sample">{f.sample_key ?? t("wbDec.noSample")}</td>
              <td>{labelOf(f.step_id)}</td>
              <td>
                {f.error_message || f.error_code || t("wbDec.noReason")}
                {n >= 2 && (
                  <span className="wb-decision__repeat" data-testid="wb-decision-repeat">
                    {" "}
                    {t("wbDec.repeat", { count: n })}
                  </span>
                )}
              </td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

export function DecisionPanel({
  threadId,
  tabId,
  panel,
  jobGroupId,
  labelOf,
  exclusion,
  onRemedy,
  verifyBudgetMs,
}: {
  threadId: string;
  tabId: string;
  panel: GraphPanel;
  jobGroupId: string;
  /** A step id in words (the tool's name); the id itself when unknown. */
  labelOf: (stepId: string) => string;
  /** The workbench's save channel for the graph's exclusion list (P5). */
  exclusion: Pick<ExcludeDeps, "exclude">;
  /** Told of an exclusion the graph does not hold (the workbench keeps the way to do it), or null once it does. */
  onRemedy: (tabId: string, info: ExclusionRemedyInfo | null) => void;
  /** How long the stored graph is read back for the exclusion (tests shorten it). */
  verifyBudgetMs?: number;
}) {
  const t = useDecisionT();
  const [view, setView] = useState<DecisionView | null>(null);
  const [loadFailed, setLoadFailed] = useState(false);
  const [reads, setReads] = useState(0);
  const [alsoGraph, setAlsoGraph] = useState(false);
  const [busy, setBusy] = useState<DecisionAction | null>(null);
  const [sent, setSent] = useState(false);
  const [reason, setReason] = useState("");
  const [error, setError] = useState<WorkbenchDecisionKey | null>(null);
  const alive = useRef(true);

  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
    };
  }, []);

  // One read per run, per pass shown, per "read again"; an answer for another run is dropped.
  useEffect(() => {
    let current = true;
    setLoadFailed(false);
    void fetchDecision(jobGroupId).then((v) => {
      if (!current) return;
      if (v === null) setLoadFailed(true);
      else setView(v);
    });
    return () => {
      current = false;
    };
  }, [jobGroupId, reads]);

  const offer = view?.offered ?? null;
  const samples = failedSamples(offer);
  const counts = failureCounts(offer, view?.history ?? []);
  const canExclude = !!offer && offer.options.includes("exclude_and_continue");
  const canRetry = !!offer && offer.options.includes("retry_failed");
  const canAccept = !!offer && offer.options.includes("accept_and_continue");

  // The exclusion of the graph, through runGraphExclusion; every outcome is a written message, and
  // one the graph does not hold stays on the workbench as a remedy (the strip is gone by then).
  const writeToGraph = useCallback(
    async (samples: string[], run: ManifestRef | null): Promise<void> => {
      const deps: ExcludeDeps = { threadId, tabId, panel, ...exclusion, budgetMs: verifyBudgetMs };
      const r = await runGraphExclusion(deps, samples, run);
      if (r === "busy") return;
      if (r === "ok") {
        onRemedy(tabId, null);
        toast.success(t("wbDec.graphDone"));
      } else if (r === "noSamples") toast.warning(t("wbDec.graphNoSamples"));
      else if (r === "changed") toast.warning(t("wbDec.graphChanged"));
      else {
        onRemedy(tabId, { tabId, samples, run });
        toast.warning(t("wbDec.graphFailed"), {
          action: { label: t("wbDec.graphRetry"), onClick: () => void writeToGraph(samples, run) },
        });
      }
    },
    [exclusion, tabId, threadId, panel, t, verifyBudgetMs, onRemedy],
  );

  const decide = useCallback(
    async (action: DecisionAction) => {
      if (!view || !offer || busy || sent) return;
      setBusy(action);
      setError(null);
      const exclude = action === "exclude_and_continue" ? failedSamples(offer) : undefined;
      const reasonArg = action === "accept_and_continue" ? (reason.trim() || undefined) : undefined;
      let out: DecisionPostResult = await postDecision(jobGroupId, action, view.pass, {
        ...(exclude ? { exclude } : {}),
        ...(reasonArg ? { reason: reasonArg } : {}),
      });
      // the answer may have been lost after the decision was stored: the backend's log decides
      if (!out.ok && out.code === "NETWORK" && (await decisionLanded(jobGroupId, view.pass, action))) {
        out = { ok: true, pass: view.pass + 1 };
      }
      if (!out.ok) {
        // an answer that never came and could not be settled: the decision may be stored all the same
        if (out.code === "NETWORK" && alsoGraph && exclude) {
          onRemedy(tabId, { tabId, samples: exclude, run: view.samples, uncertain: { group: jobGroupId, pass: view.pass, action } });
        }
        if (alive.current) {
          setBusy(null);
          setError(ERROR_KEY[out.code] ?? "wbDec.err.other");
          // the screen was out of date: ask again what the run waits for
          if (out.code === "DECISION_ALREADY_TAKEN" || out.code === "DECISION_NOT_PENDING") setReads((n) => n + 1);
        }
        return;
      }
      if (alive.current) {
        setSent(true);
        setBusy(null);
      }
      // P5: only when asked for, after the decision stands, through the save channel
      if (action === "exclude_and_continue" && alsoGraph && exclude) {
        void writeToGraph(exclude, view.samples);
      }
    },
    [view, offer, busy, sent, jobGroupId, alsoGraph, reason, writeToGraph, onRemedy, tabId],
  );

  const disabled = busy !== null || sent;
  return (
    <div className="wb-decision" role="region" aria-label={t("wbDec.state.aria")} data-testid="wb-decision">
      <div className="wb-decision__head">
        <strong>{t(offer?.kind === "verify" ? "wbDec.verifyTitle" : "wbDec.title")}</strong>
        {view && <span className="wb-decision__pass">{t("wbDec.pass", { pass: view.pass })}</span>}
      </div>
      {!view && !loadFailed && <p className="wb-decision__note" role="status">{t("wbDec.loading")}</p>}
      {loadFailed && (
        <p className="wb-decision__note" role="alert" data-testid="wb-decision-load-failed">
          {t("wbDec.loadFailed")}{" "}
          <button type="button" className="wb-ghost" onClick={() => setReads((n) => n + 1)}>
            {t("wbDec.reload")}
          </button>
        </p>
      )}
      {offer && (
        <>
          <VerifyChecksBlock offer={offer} t={t} />
          <p className="wb-decision__note">{t("wbDec.lead", { count: samples.length || offer.failed.length })}</p>
          <FailureTable offer={offer} counts={counts} labelOf={labelOf} t={t} />
          {offer.skipped_steps.length > 0 && (
            <p className="wb-decision__note">
              {t("wbDec.skipped", { steps: offer.skipped_steps.map(labelOf).join("、") })}
            </p>
          )}
          <div className="wb-decision__acts">
            <AcceptActionBlock
              canAccept={canAccept}
              disabled={disabled}
              reason={reason}
              onReasonChange={setReason}
              onAccept={() => void decide("accept_and_continue")}
              t={t}
            />
            {canRetry && (
              <div className="wb-decision__act">
                <button type="button" className="wb-decision__btn" data-testid="wb-decision-retry" disabled={disabled} onClick={() => void decide("retry_failed")}>{t("wbDec.retry")}</button>
                <span className="wb-decision__hint">{t("wbDec.retryHint")}</span>
              </div>
            )}
            <div className="wb-decision__act">
              <button
                type="button"
                className="wb-decision__btn"
                data-testid="wb-decision-exclude"
                disabled={disabled || !canExclude}
                onClick={() => void decide("exclude_and_continue")}
              >
                {t("wbDec.exclude")}
              </button>
              <span className="wb-decision__hint">
                {canExclude ? t("wbDec.excludeHint") : t("wbDec.excludeUnavailable")}
              </span>
              {canExclude && (
                <>
                  <ul className="wb-decision__excl" data-testid="wb-decision-excluded" aria-label={t("wbDec.excludedList")}>
                    {samples.map((k) => (
                      <li key={k}>
                        <label>
                          {/* all of them, always: the backend refuses an exclusion that misses one (P15) */}
                          <input type="checkbox" checked disabled readOnly data-testid="wb-decision-excl" data-sample={k} />
                          {k}
                        </label>
                      </li>
                    ))}
                  </ul>
                  <label className="wb-decision__also">
                    <input
                      type="checkbox"
                      data-testid="wb-decision-graph"
                      checked={alsoGraph}
                      disabled={disabled}
                      onChange={(e) => setAlsoGraph(e.target.checked)}
                    />
                    {t("wbDec.alsoGraph")}
                  </label>
                  <span className="wb-decision__hint">{t("wbDec.alsoGraphHint")}</span>
                </>
              )}
            </div>
          </div>
        </>
      )}
      {sent && (
        <p className="wb-decision__note" role="status" data-testid="wb-decision-sent">
          {t("wbDec.submitting")}
        </p>
      )}
      {error && (
        <p className="wb-decision__note wb-decision__err" role="alert" data-testid="wb-decision-error">
          {t(error)}
        </p>
      )}
    </div>
  );
}
