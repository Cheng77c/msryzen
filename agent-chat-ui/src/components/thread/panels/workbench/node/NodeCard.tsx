// NodeCard — the canvas node body as plain React (no X6 import). GraphCanvas
// renders it inside its X6 react-shape; the caller resolves the family colour.
"use client";

import React from "react";

import { isTranslationKey, translate, useT, type Lang, type Translator } from "@/i18n";
import { translateNodeDetail, useNodeDetailT } from "@/i18n/node-detail";
import { translateVisible, useVisibleT } from "@/i18n/workbench-visible";

import { FAILED_STATUSES, runStatusLabel } from "../lib/runStatus";
import { statusWithShards, type ShardSummary } from "../lib/shards";
import {
  formatVerificationReason,
  formatVerificationTooltip,
  verificationLabelKey,
  verificationTone,
  type VerificationSummary,
} from "../lib/verification";

export const NODE_W = 210;
export const NODE_H = 100;

export type NodeCardData = {
  step_id: string;
  family: string;
  tool: string;
  /** 显示名（注册表里的 label）；缺省时退回 tool 标识 */
  toolLabel?: string;
  paramsCount: number;
  dimmed: boolean;
  selected: boolean;
  dataMissing: boolean;
  runStatus: string | null;
  /** Why the step failed (the backend's error message, whole); shown as its
   *  first line, the rest in the tooltip. */
  runError?: string | null;
  /** A step that fans out over its inputs: how many shards, how many done. */
  runShards?: ShardSummary | null;
  /** Result verification outcome for completed steps. */
  verification?: VerificationSummary | null;
  /** One of this step's runs is pinned — downstream consumes its products
   *  instead of whichever run finished most recently. */
  pinned?: boolean;
  /** The tool was switched off in settings: the node stays, but cannot run. */
  disabled?: boolean;
  /** 连线进行中临时高亮：'valid' 合法落点、'invalid' 链路不允许（FR-2）。 */
  connectHint?: "valid" | "invalid" | null;
  /** Titles of the datasets this step still needs ("序列库 FASTA、通道注释").
   *  Strings, not arrays: X6's setData deep-merges arrays index by index. */
  needInputs?: string | null;
  /** The first file chosen for this step's own slots, and how many in all. */
  inputFile?: string | null;
  inputFileCount?: number;
  /** No slot of its own — every input arrives over an edge. */
  upstreamOnly?: boolean;
  /** Pulse briefly: a run was refused because this step lacks data. */
  flash?: boolean;
  /** The UI language. On the canvas X6 renders the card in a React root of
   *  its own, outside the app's language context, where it would fall back to
   *  the default language; the canvas passes the current one here. */
  lang?: Lang;
};

export type FamilyColor = { bg: string; border: string };

function statusClass(status: string | null): string {
  if (!status) return "";
  switch (status) {
    case "RUNNING": return " bu-node--running";
    case "COMPLETED": return " bu-node--done";
    case "FAILED":
    case "SUBMIT_FAILED": return " bu-node--failed";
    case "CANCEL_REQUESTED": return " bu-node--running";
    case "QUEUED":
    case "PENDING":
    case "PENDING_RESOURCE": return " bu-node--queued";
    default: return "";
  }
}

function statusPill(
  status: string | null,
  shards: ShardSummary | null | undefined,
  tv: (key: Parameters<typeof translateVisible>[1], params?: Record<string, string | number>) => string,
): React.ReactNode {
  if (!status) return null;
  const label = statusWithShards(runStatusLabel(status, tv), shards, tv, status === "FAILED");
  const title = shards
    ? tv("wbv.shards.title", { total: shards.total, done: shards.done, failed: shards.failed, live: shards.live })
    : undefined;
  switch (status) {
    case "RUNNING":
    case "CANCEL_REQUESTED":
      return (
        <span className="bu-node__status bu-node__status--running" title={title}>
          <span className="bu-node__status-spinner" />
          {label}
        </span>
      );
    case "COMPLETED":
      return <span className="bu-node__status bu-node__status--done" title={title}>{label}</span>;
    case "FAILED":
    case "SUBMIT_FAILED":
      return <span className="bu-node__status bu-node__status--failed" title={title}>{label}</span>;
    case "QUEUED":
    case "PENDING":
    case "PENDING_RESOURCE":
      return <span className="bu-node__status bu-node__status--queued" title={title}>{label}</span>;
    case "CANCELLED":
      return <span className="bu-node__status bu-node__status--cancelled" title={title}>{label}</span>;
    case "INTERRUPTED":
      return <span className="bu-node__status bu-node__status--interrupted" title={title}>{label}</span>;
    default:
      return <span className="bu-node__status" title={title}>{label}</span>;
  }
}

/** What the card says about its inputs: the dataset it still needs, the file
 *  it was given, or that it reads upstream. Null → the params count stays. */
function inputsSummary(data: NodeCardData, t: Translator): React.ReactNode {
  const id = data.step_id;
  if (data.needInputs) {
    return (
      <span
        className="bu-node__badge--warn bu-node__inputs"
        data-testid={`wb-card-need-${id}`}
        title={t("workbench.card.pending", { what: data.needInputs })}
      >
        <span className="bu-node__badge-dot" />
        <span className="bu-node__inputs-text">
          {t("workbench.card.pending", { what: data.needInputs })}
        </span>
      </span>
    );
  }
  if (data.inputFile) {
    const more = (data.inputFileCount ?? 1) - 1;
    return (
      <span className="bu-node__inputs" data-testid={`wb-card-inputs-${id}`}>
        <span className="bu-node__chip" data-testid={`wb-card-file-${id}`} title={data.inputFile}>
          {data.inputFile.split("/").pop() || data.inputFile}
        </span>
        {more > 0 && <span className="bu-node__meta">+{more}</span>}
      </span>
    );
  }
  if (data.upstreamOnly) {
    return (
      <span className="bu-node__meta bu-node__inputs" data-testid={`wb-card-inputs-${id}`}>
        {t("workbench.inputs.upstream")}
      </span>
    );
  }
  return null;
}

const renderVerificationBadge = (
  data: NodeCardData,
  nd: (key: Parameters<typeof translateNodeDetail>[1], params?: Record<string, string | number>) => string,
): React.ReactNode => {
  if (data.runStatus !== "COMPLETED" || !data.verification) return null;
  const { status, reasons } = data.verification;
  const label = nd(verificationLabelKey(status));
  const tone = verificationTone(status);
  const details = reasons.map((r) => formatVerificationTooltip(r, nd)).join("; ");
  const title = details ? `${label} — ${details}` : label;
  return (
    <span
      className={`bu-node__verify bu-node__verify--${tone}`}
      data-testid={`wb-card-verification-${data.step_id}`}
      data-verification-status={status}
      title={title}
    >
      {label}
    </span>
  );
};

const renderVerificationReason = (
  data: NodeCardData,
  nd: (key: Parameters<typeof translateNodeDetail>[1], params?: Record<string, string | number>) => string,
): React.ReactNode => {
  if (data.runStatus !== "COMPLETED" || data.verification?.status !== "unverified") return null;
  const first = data.verification.reasons[0];
  if (!first) return null;
  return (
    <div
      className="bu-node__verify-reason"
      data-testid={`wb-card-verification-reason-${data.step_id}`}
      title={data.verification.reasons.map((r) => formatVerificationTooltip(r, nd)).join("; ")}
    >
      {formatVerificationReason(first, nd)}
    </div>
  );
};

export function NodeCard({ data, familyColor }: { data: NodeCardData; familyColor: FamilyColor }) {
  const contextT = useT();
  const contextNd = useNodeDetailT();
  const contextTv = useVisibleT();
  const lang = data.lang;
  const tv: typeof contextTv = lang ? (key, params) => translateVisible(lang, key, params) : contextTv;
  const nd: typeof contextNd = lang ? (key, params) => translateNodeDetail(lang, key, params) : contextNd;
  const familyKey = `family.${data.family}`;
  const t: Translator = lang ? (key, params) => translate(lang, key, params) : contextT;
  const hint = data.connectHint;
  const cls =
    "bu-node" +
    (data.selected ? " bu-node--selected" : "") +
    (data.flash ? " bu-node--flash" : "") +
    // 连线进行中：合法落点用与 :hover 同款的提升（非蓝框），见 base-panel.css。
    (hint === "valid" ? " bu-node--connectable" : "") +
    statusClass(data.runStatus);

  return (
    <div
      className={cls}
      data-testid={`bu-node-${data.step_id}`}
      style={{
        // Family accent for the dot
        ["--bu-family" as never]: familyColor.border,
        ["--bu-family-soft" as never]: familyColor.bg,
        width: NODE_W,
        height: NODE_H,
        // 连线进行中：合法落点强制满不透明（盖过 lineage 变暗，呈现得像 hover），
        // 非法落点变暗；未拖线时按 lineage(dimmed) 正常处理。
        opacity:
          hint === "valid" ? 1 : hint === "invalid" ? 0.3 : data.dimmed ? 0.35 : 1,
        transition:
          "opacity 180ms ease, box-shadow 180ms ease, border-color 180ms ease",
      }}
    >
      <div className="bu-node__top">
        <span className="bu-node__family">
          <span className="bu-node__dot" />
          {isTranslationKey(familyKey) ? t(familyKey) : data.family}
        </span>
        {renderVerificationBadge(data, nd)}
      </div>
      <div className="bu-node__divider" />
      <div className="bu-node__title" style={{ flexShrink: 0 }}>{data.toolLabel ?? data.tool}</div>
      {renderVerificationReason(data, nd)}
      {data.runStatus && FAILED_STATUSES.has(data.runStatus) && data.runError && (
        <div
          className="bu-node__error"
          data-testid={`bu-node-error-${data.step_id}`}
          title={data.runError}
          style={{
            flexShrink: 0,
            // The card is a fixed 100px; pull the line into the card's own gaps.
            margin: "-4px 0 -5px",
            fontSize: 11,
            lineHeight: 1.25,
            color: "var(--danger)",
            whiteSpace: "nowrap",
            overflow: "hidden",
            textOverflow: "ellipsis",
          }}
        >
          {data.runError.split("\n").find((l) => l.trim()) ?? data.runError}
        </div>
      )}
      <div className="bu-node__meta-row">
        {inputsSummary(data, t) ?? (
          <span className="bu-node__meta">
            {lang
              ? translateNodeDetail(lang, "nd.card.params", { count: data.paramsCount })
              : contextNd("nd.card.params", { count: data.paramsCount })}
          </span>
        )}
        {data.runStatus
          ? <span data-testid={`bu-node-status-${data.step_id}`}>{statusPill(data.runStatus, data.runShards, tv)}</span>
          : data.dataMissing && !data.needInputs
            ? (
              <span className="bu-node__badge--warn">
                <span className="bu-node__badge-dot" />
                {t("workbench.inputs.pending")}
              </span>
            )
            : null}
        {data.disabled && (
          <span
            className="bu-node__badge--warn"
            data-testid={`bu-node-disabled-${data.step_id}`}
            title={t("workbench.card.disabledTitle")}
          >
            <span className="bu-node__badge-dot" />
            {t("workbench.card.disabled")}
          </span>
        )}
        {data.pinned && (
          <span
            className="bu-node__badge--pin"
            data-testid={`bu-node-pinned-${data.step_id}`}
            title={t("workbench.card.pinnedTitle")}
          >
            {t("workbench.card.pinned")}
          </span>
        )}
      </div>
    </div>
  );
}
