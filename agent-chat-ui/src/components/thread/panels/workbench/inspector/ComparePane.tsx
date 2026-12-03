// ComparePane — the comparison of two to six graphs, in the inspector (phase 4,
// design §5). It renders what `GET /dag-compare` returns and computes no number
// of its own. A metric the backend marks not comparable keeps its numbers side
// by side and gets no difference; a failed or late request is a message with a
// retry, never an empty table.
"use client";

import React from "react";
import { X } from "lucide-react";

import { useCompareCode, useCompareT, type CompareT } from "@/i18n/compare";
import {
  isLiveRunState,
  type CompareBy,
  type CompareCell,
  type CompareMetric,
  type CompareStep,
  type DagCompare,
} from "@/lib/dag-compare";
import { useDagCompare } from "../hooks/useDagCompare";
import "./compare.css";

/** Backend reasons carry English text; known codes are rendered from the dictionary, unknown ones keep the message as a note. */
const driftText = (t: CompareT, d: { code: string; message: string; param?: string }): string => {
  const m = /was (.+), now (.+)$/.exec(d.message);
  switch (d.code) {
    case "params_changed":
    case "defaults_changed":
      return m && d.param ? t(`compare.drift.${d.code}`, { param: d.param, from: m[1], to: m[2] }) : d.message;
    case "version_changed":
      return m ? t("compare.drift.version_changed", { from: m[1], to: m[2] }) : d.message;
    case "binary_changed":
      return t("compare.drift.binary_changed");
    default:
      return d.message;
  }
};

const fmtValue = (v: unknown): string =>
  v === null || v === undefined ? "—" : typeof v === "object" ? JSON.stringify(v) : String(v);
const fmtDelta = (d: number): string => (d > 0 ? `+${d}` : String(d));

export type CompareTarget = {
  threadId: string;
  tabIds: readonly string[];
  baseline: string;
  /** Changes when a member's run starts or ends. */
  refresh: string;
  /** Titles known to the workbench, for the time before the answer arrives. */
  titles: Readonly<Record<string, string>>;
  /** What `tabIds` names: graphs (the default) or same-tool nodes (D1b). For nodes
   *  the answer's own title is only the tool, so the workbench's titles are used. */
  by?: CompareBy;
};

export function ComparePane({
  target, onBaselineChange, onClose,
}: {
  target: CompareTarget;
  onBaselineChange: (tabId: string) => void;
  onClose: () => void;
}) {
  const t = useCompareT();
  const { state, retry } = useDagCompare(
    target.threadId, target.tabIds, target.baseline, target.refresh,
    undefined, target.by ?? "tabs",
  );

  return (
    <section className="nd-sec cmp" data-testid="compare-pane">
      <div className="cmp__head">
        <h4 className="nd-sec__title">{t(target.by === "nodes" ? "compare.nodes.title" : "compare.title")}</h4>
        <label className="cmp__base">
          <span>{t(target.by === "nodes" ? "compare.nodes.baselinePick" : "compare.baselinePick")}</span>
          <select
            data-testid="compare-baseline"
            value={target.baseline}
            onChange={(e) => onBaselineChange(e.target.value)}
          >
            {target.tabIds.map((id) => (
              <option key={id} value={id}>{target.titles[id] ?? id}</option>
            ))}
          </select>
        </label>
        <button
          type="button"
          className="nd-btn nd-btn--icon"
          data-testid="compare-close"
          aria-label={t("compare.close")}
          title={t("compare.close")}
          onClick={onClose}
        >
          <X size={14} strokeWidth={1.6} aria-hidden />
        </button>
      </div>

      {state.status === "loading" && (
        <div className="nd-empty" role="status" data-testid="compare-loading">{t("compare.loading")}</div>
      )}
      {state.status === "error" && (
        <div className="cmp__error" role="alert" data-testid="compare-error" data-kind={state.kind}>
          <span>
            {state.kind === "http"
              ? t("compare.err.http", {
                  status: state.httpStatus ?? 0,
                  message: state.message ? `${t("compare.colon")}${state.message}` : "",
                })
              : t(`compare.err.${state.kind}` as "compare.err.timeout")}
          </span>
          <button type="button" className="nd-btn nd-btn--sm" data-testid="compare-retry" onClick={retry}>
            {t("compare.retry")}
          </button>
        </div>
      )}
      {state.status === "ok" && (
        <CompareBody
          doc={state.data} t={t}
          titles={target.by === "nodes" ? target.titles : undefined}
        />
      )}
    </section>
  );
}

function CompareBody(
  { doc, t, titles }: { doc: DagCompare; t: CompareT; titles?: Readonly<Record<string, string>> },
) {
  const code = useCompareCode();
  const title = (id: string) => titles?.[id] ?? doc.members.find((m) => m.tab_id === id)?.title ?? id;
  const live = new Set(
    doc.members.filter((m) => isLiveRunState(m.run?.state)).map((m) => m.tab_id),
  );
  const reasonText = (codes: readonly string[] | undefined) =>
    (codes ?? []).map((c) => code("compare.reason", c)).join(t("compare.listSep"));
  const check = doc.dataset_check;

  return (
    <>
      {check && (
        <div className="cmp__dataset" data-testid="compare-dataset">
          {t(check.same === true ? "compare.dataset.same"
            : check.same === false ? "compare.dataset.differs" : "compare.dataset.unknown")}
          {check.detail ? `${t("compare.colon")}${check.detail}` : ""}
        </div>
      )}

      <div className="cmp__scroll">
        <table className="cmp__table" data-testid="compare-members">
          <thead>
            <tr>
              <th scope="col">{t("compare.col.metric")}</th>
              {doc.members.map((m) => (
                <th scope="col" key={m.tab_id} data-testid={`compare-col-${m.tab_id}`}>
                  <div className="cmp__colname">
                    {titles?.[m.tab_id] ?? m.title}
                    {m.tab_id === doc.baseline && <span className="cmp__chip">{t("compare.baseline")}</span>}
                  </div>
                  <div className="cmp__colsub">
                    {m.variant_of ? t("compare.variantOf", { name: title(m.variant_of.tab_id) }) : ""}
                  </div>
                  {!titles && (
                    <div className="cmp__colsub" data-testid={`compare-run-${m.tab_id}`}>
                      {!m.run ? t("compare.noRun")
                        : live.has(m.tab_id) ? t("compare.running")
                        : t("compare.state", { state: code("compare.runState", m.run.state) })}
                    </div>
                  )}
                </th>
              ))}
            </tr>
          </thead>
          <tbody data-testid="compare-metrics">
            {doc.metrics.length === 0 && (
              <tr><td colSpan={doc.members.length + 1} className="nd-empty">{t("compare.noMetrics")}</td></tr>
            )}
            {doc.metrics.map((m) => (
              <MetricRow key={`${m.step}:${m.metric}`} m={m} doc={doc} live={live} t={t} reasonText={reasonText} />
            ))}
          </tbody>
        </table>
      </div>

      <ParamsBlock doc={doc} t={t} title={title} />
      <OverlapBlock doc={doc} t={t} title={title} />

      {doc.warnings.length > 0 && (
        <div data-testid="compare-warnings">
          <h5 className="cmp__sub">{t("compare.warnings")}</h5>
          <ul className="cmp__list">
            {doc.warnings.map((w, i) => (
              <li key={`${w.code}:${i}`}><span className="cmp__code">{w.code}</span> {w.message}</li>
            ))}
          </ul>
        </div>
      )}
    </>
  );
}

function MetricRow({
  m, doc, live, t, reasonText,
}: {
  m: CompareMetric; doc: DagCompare; live: Set<string>; t: CompareT;
  reasonText: (codes: readonly string[] | undefined) => string;
}) {
  const code = useCompareCode();
  const comparable = m.comparable;
  return (
    <tr
      data-testid="compare-metric"
      data-metric={m.metric}
      data-comparable={comparable ? "true" : "false"}
      className={comparable ? undefined : "cmp__row--muted"}
    >
      <th scope="row" title={m.definition}>
        <div>{m.metric}</div>
        <div className="cmp__colsub">{m.definition}</div>
        {!comparable && (
          <div className="cmp__why" data-testid="compare-why">
            {t("compare.notComparable", { reasons: reasonText(m.reasons) })}
          </div>
        )}
      </th>
      {doc.members.map((mem) => {
        const cell: CompareCell | undefined = m.per_member[mem.tab_id];
        const isLive = live.has(mem.tab_id);
        const delta = comparable && !isLive ? m.delta_vs_baseline?.[mem.tab_id] : undefined;
        return (
          <td key={mem.tab_id} data-testid={`compare-cell-${mem.tab_id}`}>
            {isLive ? (
              <span className="cmp__na">—</span>
            ) : cell && cell.value !== null && cell.value !== undefined ? (
              <>
                <span className="cmp__num">{String(cell.value)}</span>
                {delta !== undefined && (
                  <span className="cmp__delta" data-testid="compare-delta">{fmtDelta(delta)}</span>
                )}
                {cell.facts_stale && <div className="cmp__colsub">{t("compare.stale")}</div>}
                {cell.coverage?.complete === false && (
                  <div className="cmp__colsub">{t("compare.reason.COVERAGE_PARTIAL")}</div>
                )}
              </>
            ) : (
              <span className="cmp__na">
                —{cell?.reason ? <span className="cmp__colsub"> {code("compare.reason", cell.reason)}</span> : null}
              </span>
            )}
          </td>
        );
      })}
    </tr>
  );
}

function ParamsBlock({
  doc, t, title,
}: { doc: DagCompare; t: CompareT; title: (id: string) => string }) {
  const code = useCompareCode();
  const steps: CompareStep[] = doc.steps ?? [];
  const sharing = steps.flatMap((s) =>
    s.per_member.filter((p) => p.same_node_as_baseline === true).map((p) => ({ s, p })));
  const reuse = steps.flatMap((s) =>
    s.per_member.filter((p) => p.via !== "own").map((p) => ({ s, p })));
  return (
    <div data-testid="compare-params">
      <h5 className="cmp__sub">{t("compare.params")}</h5>
      {steps.length === 0 && <div className="nd-empty" data-testid="compare-no-steps">{t("compare.noSteps")}</div>}
      {steps.map((s) => (
        <div key={s.align_key} className="cmp__step" data-testid="compare-step" data-step={s.align_key}>
          <div className="cmp__stephead">{t("compare.paramsStep", { step: s.align_key })}{s.tool ? ` · ${s.tool}` : ""}</div>
          {s.params_diff === null ? (
            <div className="nd-empty" data-testid="compare-params-unknown">{t("compare.paramsUnknown")}</div>
          ) : s.params_diff.length === 0 ? (
            <div className="nd-empty">{t("compare.paramsSame")}</div>
          ) : (
            <div className="cmp__scroll">
              <table className="cmp__table">
                <thead>
                  <tr>
                    <th scope="col">{t("compare.col.param")}</th>
                    <th scope="col">{t("compare.col.member")}</th>
                    <th scope="col">{t("compare.col.baselineValue")}</th>
                    <th scope="col">{t("compare.col.otherValue")}</th>
                    <th scope="col">{t("compare.col.source")}</th>
                  </tr>
                </thead>
                <tbody>
                  {s.params_diff.map((d) => (
                    <tr key={`${d.member}:${d.param}`} data-testid="compare-param-row" data-param={d.param}>
                      <th scope="row">{d.param}</th>
                      <td>{title(d.member)}</td>
                      <td className="cmp__num">{fmtValue(d.baseline)}</td>
                      <td className="cmp__num">{fmtValue(d.other)}</td>
                      <td>
                        {d.kind ? t(`compare.paramKind.${d.kind}` as "compare.paramKind.changed") : ""}
                        {d.by?.other ? ` · ${code("compare.by", d.by.other)}` : ""}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {(s.ignored_params?.length ?? 0) > 0 && (
            <div className="cmp__colsub" data-testid="compare-ignored">
              {t("compare.ignored", {
                items: [...new Map(s.ignored_params!.map((i) => [`${i.param}|${i.why}`, i])).values()]
                  .map((i) => t("compare.ignoredItem", { param: i.param, why: code("compare.ignoredWhy", i.why) }))
                  .join(t("compare.listSep")),
              })}
            </div>
          )}
          {(s.input_diff?.length ?? 0) > 0 && (
            <ul className="cmp__list" data-testid="compare-input-diff">
              <li className="cmp__colsub">{t("compare.inputs")}</li>
              {s.input_diff!.map((d) => (
                <li key={`${d.member}:${d.param}`}>
                  {title(d.member)} · {d.param}: {fmtValue(d.baseline)} → {fmtValue(d.other)}
                </li>
              ))}
            </ul>
          )}
          {(s.drift?.length ?? 0) > 0 && (
            <ul className="cmp__list" data-testid="compare-drift">
              <li className="cmp__colsub">{t("compare.drift")}</li>
              {s.drift!.map((d, i) => (
                <li key={`${d.member}:${d.code}:${i}`}>{title(d.member)} · {driftText(t, d)}</li>
              ))}
            </ul>
          )}
        </div>
      ))}
      {reuse.length > 0 && (
        <ul className="cmp__list" data-testid="compare-reuse">
          <li className="cmp__colsub">{t("compare.reuse")}</li>
          {reuse.map(({ s, p }) => (
            <li key={`${s.align_key}:${p.tab_id}`} data-testid="compare-reuse-row" data-shared={p.same_node_as_baseline ? "true" : "false"}>
              {p.same_node_as_baseline
                ? t("compare.sharedUpstream", { name: title(p.tab_id) })
                : `${title(p.tab_id)} · ${s.align_key}`}
              {" · "}{code("compare.via", p.via)}
            </li>
          ))}
        </ul>
      )}
      {/* sharing without a `via` other than own cannot occur, but a shared node is stated either way */}
      {reuse.length === 0 && sharing.length > 0 && (
        <ul className="cmp__list" data-testid="compare-reuse">
          {sharing.map(({ s, p }) => (
            <li key={`${s.align_key}:${p.tab_id}`} data-testid="compare-reuse-row" data-shared="true">
              {t("compare.sharedUpstream", { name: title(p.tab_id) })}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function OverlapBlock({
  doc, t, title,
}: { doc: DagCompare; t: CompareT; title: (id: string) => string }) {
  return (
    <div data-testid="compare-overlap">
      <h5 className="cmp__sub">{t("compare.overlap")}</h5>
      {doc.overlap.length === 0 && <div className="nd-empty">{t("compare.overlapNone")}</div>}
      {doc.overlap.map((o) => (
        <div key={`${o.step}:${o.role}`} className="cmp__step" data-testid="compare-overlap-item" data-role={o.role}>
          <div className="cmp__stephead">{o.role} · {o.step}</div>
          <div className="cmp__colsub">{o.key_rule}</div>
          {!o.complete || !o.pairs ? (
            <div className="nd-empty" data-testid="compare-overlap-incomplete">{t("compare.overlapIncomplete")}</div>
          ) : (
            <div className="cmp__scroll">
              {o.pairs.map((p) => (
                <table className="cmp__table" key={`${p.a}:${p.b}`} data-testid="compare-overlap-pair">
                  <thead>
                    <tr>
                      <th scope="col">{t("compare.col.pair")}</th>
                      <th scope="col">{t("compare.col.both")}</th>
                      <th scope="col">{t("compare.col.only", { name: title(p.a) })}</th>
                      <th scope="col">{t("compare.col.only", { name: title(p.b) })}</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <th scope="row">{title(p.a)} / {title(p.b)}</th>
                      <td className="cmp__num" data-testid="overlap-both">{p.both}</td>
                      <td className="cmp__num" data-testid="overlap-only-a">{p.only_a}</td>
                      <td className="cmp__num" data-testid="overlap-only-b">{p.only_b}</td>
                    </tr>
                  </tbody>
                </table>
              ))}
            </div>
          )}
        </div>
      ))}
    </div>
  );
}
