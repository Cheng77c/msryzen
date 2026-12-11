// InputsSection — a step's inputs (design §12.1), in three parts:
//
//   1. 需要你选的数据 — the dataset slots this step consumes. The picks are
//      tab-level (the whole graph shares them); this is only where they are
//      chosen, on the step that reads them.
//   2. 来自上游 — the steps wired into it.
//   3. What its last run actually read. The canvas draws edges, but an edge is
//      execution order: it cannot say which artifact filled which role, and a
//      param injection has no edge at all. The runner records what it resolved,
//      and `/dag-tab-status` hands that back per step, so this renders the
//      record rather than re-deriving it from the graph.
"use client";

import React from "react";
import { ArrowLeft, ArrowRight, FileText, X } from "lucide-react";

import { isTranslationKey, useT, type Translator } from "@/i18n";
import { useNodeDetailT } from "@/i18n/node-detail";
import { resolvePinRescoringTool } from "@/lib/tool-registry/roles";
import { useToolRegistrySnapshot } from "@/lib/tool-registry/useToolRegistry";

import type { NodeRunInfo } from "../../bottom-up/hooks/useDagTabStatus";
import { describeResolvedInput } from "../../bottom-up/plugins/provenance";
import { SLOTS, type DatasetRole, type StepSlot } from "../lib/dataSlots";

export type InputSlotView = StepSlot & { files: readonly string[] };

const baseName = (p: string) => p.split("/").pop() || p;

/** A row whose role the backend could not name: it groups files of more than
 *  one kind, so `role` comes back null. It still needs a stable anchor. */
const UNKNOWN_ROLE = "unknown";

/** The display name for a resolved input's role.
 *
 *  The backend sends a stable English id (`spectra`, `database`, `pin`,
 *  `pepxml`, `psm_tsv`, or null) and the dictionary owns the wording — the id
 *  is also the `data-testid` anchor, which is exactly why it must not be the
 *  display text. An id the dictionary does not know is shown verbatim: threads
 *  recorded before the change carry a Chinese role there, and those rows must
 *  keep reading correctly. */
function roleLabel(role: string | null, t: Translator, pinToolLabel: string): string {
  const key = `inputRole.${role ?? UNKNOWN_ROLE}`;
  if (!isTranslationKey(key)) return role as string;
  return key === "inputRole.pin" ? t("inputRole.pin", { tool: pinToolLabel }) : t(key);
}

function Slot({
  slot,
  onPick,
  onRemove,
}: {
  slot: InputSlotView;
  onPick?: (role: DatasetRole) => void;
  onRemove?: (role: DatasetRole, path: string) => void;
}) {
  const t = useT();
  const meta = SLOTS[slot.role];
  const chosen = slot.files.length > 0;
  return (
    <div
      className={"wb-slot" + (!chosen && slot.required ? " wb-slot--missing" : "")}
      data-testid={`wb-input-slot-${slot.role}`}
    >
      <div className="wb-slot__top">
        <span className="wb-slot__title">{t(meta.titleKey)}</span>
        {chosen ? (
          <span className="wb-slot__state wb-slot__state--ok">
            {t("workbench.slot.chosen", { count: slot.files.length })}
          </span>
        ) : (
          <span className="wb-slot__state wb-slot__state--miss">
            {t(slot.required ? "workbench.slot.required" : "workbench.slot.optional")}
            {" · "}
            {t("workbench.slot.notChosen")}
          </span>
        )}
      </div>
      <div className="wb-slot__exts">
        {meta.exts.map((e) => (
          <span key={e} className="bu-inputs-view__exts">{e}</span>
        ))}
      </div>
      {chosen && (
        <div className="wb-slot__files">
          {slot.files.map((p) => (
            <div key={p} className="wb-slot__file" title={p} data-testid={`wb-input-file-${slot.role}`}>
              <span className="wb-slot__fname">{baseName(p)}</span>
              <button
                type="button"
                className="wb-slot__remove"
                aria-label={t("workbench.slot.remove", { name: baseName(p) })}
                data-testid={`wb-input-remove-${slot.role}`}
                onClick={() => onRemove?.(slot.role, p)}
              >
                <X size={11} aria-hidden />
              </button>
            </div>
          ))}
        </div>
      )}
      <div className="wb-slot__actions">
        <span className="wb-slot__note">{t(meta.noteKey)}</span>
        <button
          type="button"
          className="bu-inputs-view__pick"
          data-testid={`wb-input-pick-${slot.role}`}
          onClick={() => onPick?.(slot.role)}
        >
          {!chosen
            ? t("workbench.slot.choose")
            : meta.multi
              ? t("workbench.slot.add")
              : t("workbench.slot.replace")}
        </button>
      </div>
    </div>
  );
}

/** A neighbouring step, as a row that selects it. */
function StepLink({
  step,
  dir,
  onSelectStep,
}: {
  step: { step_id: string; label: string };
  dir: "up" | "down";
  onSelectStep?: (stepId: string) => void;
}) {
  const nd = useNodeDetailT();
  const Icon = dir === "up" ? ArrowLeft : ArrowRight;
  return (
    <button
      type="button"
      className="nd-steplink wb-upstream-row"
      data-testid={`${dir === "up" ? "upstream" : "downstream"}-${step.step_id}`}
      title={nd("nd.goToStep", { name: step.label })}
      onClick={() => onSelectStep?.(step.step_id)}
    >
      <Icon size={13} strokeWidth={1.6} aria-hidden />
      <span>{step.label}</span>
    </button>
  );
}

export function InputsSection({
  run,
  slots = [],
  upstream = [],
  downstream = [],
  onPick,
  onRemove,
  onSelectStep,
}: {
  run: NodeRunInfo | null;
  slots?: readonly InputSlotView[];
  /** The steps wired into this one, by label. */
  upstream?: readonly { step_id: string; label: string }[];
  /** The steps this one feeds, by label. */
  downstream?: readonly { step_id: string; label: string }[];
  onPick?: (role: DatasetRole) => void;
  onRemove?: (role: DatasetRole, path: string) => void;
  /** Select another step (a row of 上游 / 下游). */
  onSelectStep?: (stepId: string) => void;
}) {
  const t = useT();
  const nd = useNodeDetailT();
  const snap = useToolRegistrySnapshot();
  const pinToolLabel = resolvePinRescoringTool(snap)?.label ?? "PIN";
  const resolved = run?.resolved_inputs ?? [];

  return (
    <section className="nd-sec bu-inputs-view" data-testid="inputs-section">
      {slots.length > 0 && (
        <div className="wb-inputs__group">
          <h4 className="nd-sec__title">{t("workbench.inputs.pending")}</h4>
          {slots.map((slot) => (
            <Slot key={slot.role} slot={slot} onPick={onPick} onRemove={onRemove} />
          ))}
        </div>
      )}
      {upstream.length > 0 && (
        <div className="wb-inputs__group">
          <h4 className="nd-sec__title">{t("workbench.inputs.upstream")}</h4>
          {upstream.map((u) => (
            <StepLink key={u.step_id} step={u} dir="up" onSelectStep={onSelectStep} />
          ))}
        </div>
      )}
      <div className="wb-inputs__group">
        <h4 className="nd-sec__title">{nd("nd.inputs.read")}</h4>
        {resolved.length === 0 ? (
          <div className="nd-empty" data-testid="inputs-empty">
            {run ? nd("nd.inputs.notRecorded") : t("workbench.inputs.empty")}
          </div>
        ) : (
          resolved.map((ri, i) => {
            const badge = describeResolvedInput(ri, t);
            // testid 用后端给的 role 原文，没有就退到 `unknown`——锚点不能跟着
            // 语言变，也不能因为后端说不出角色就没有锚点。
            const role = ri.role ?? UNKNOWN_ROLE;
            return (
              <div
                key={`${role}-${i}`}
                data-testid={`input-row-${role}`}
                className={
                  "nd-read bu-inputs-view__row--" +
                  (badge.kind === "external" ? "ok" : "upstream")
                }
              >
                <div className="nd-read__head">
                  <span className="nd-read__role">{roleLabel(ri.role, t, pinToolLabel)}</span>
                  <span
                    className="nd-read__src"
                    title={
                      badge.kind === "param"
                        ? t("workbench.inputs.viaParam")
                        : undefined
                    }
                  >
                    {badge.label}
                  </span>
                </div>
                <div className="nd-read__files">
                  {ri.files.length === 0 ? (
                    <span className="nd-empty">{t("workbench.inputs.noFiles")}</span>
                  ) : (
                    ri.files.map((f) => (
                      <span key={f} className="nd-file" title={f}>
                        <FileText size={12} strokeWidth={1.6} aria-hidden />
                        <span className="nd-file__name">{f.split("/").pop() || f}</span>
                      </span>
                    ))
                  )}
                </div>
              </div>
            );
          })
        )}
      </div>
      {downstream.length > 0 && (
        <div className="wb-inputs__group">
          <h4 className="nd-sec__title">{nd("nd.overview.downstream")}</h4>
          {downstream.map((d) => (
            <StepLink key={d.step_id} step={d} dir="down" onSelectStep={onSelectStep} />
          ))}
        </div>
      )}
    </section>
  );
}
