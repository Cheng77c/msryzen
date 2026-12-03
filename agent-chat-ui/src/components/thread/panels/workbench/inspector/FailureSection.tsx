// FailureSection — why the selected step failed (UI-2 / W4).
//
// The backend records `error_code` and `error_message` for a failed node; the
// canvas used to show only the word "failed". The message can run to many
// lines (it carries the tool's own words), so it is folded past a few lines
// and can be copied whole. A step that fans out lists each failed shard.
"use client";

import React, { useState } from "react";

import { useVisibleT } from "@/i18n/workbench-visible";
import { useWorkbenchPaletteT } from "@/i18n/workbench-palette";
import { describeIssue, sampleFailureCode } from "@/lib/submit-refusal";

import { REASON_STATUSES } from "../lib/runStatus";
import type { AggregatedRun, RunFailure } from "../lib/shards";

const FOLD_LINES = 6;
const FOLD_CHARS = 600;

function isLong(text: string): boolean {
  return text.split("\n").length > FOLD_LINES || text.length > FOLD_CHARS;
}

function FailureItem({ failure, index }: { failure: RunFailure; index: number }) {
  const tv = useVisibleT();
  const wp = useWorkbenchPaletteT();
  const text = failure.error_message?.trim() ?? "";
  // A failure that comes from how files belong to samples is explained in writing
  // above the tool's own words.
  const sampleCode = sampleFailureCode(failure.error_code, text);
  const long = isLong(text);
  const [expanded, setExpanded] = useState(false);
  const [copied, setCopied] = useState(false);
  const collapsed = long && !expanded;

  const copy = () => {
    void navigator.clipboard?.writeText(text).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    });
  };

  return (
    <div className="nd-fail" data-testid={`failure-item-${index}`}>
      <div className="nd-fail__head">
        {failure.shard && <span className="nd-flag">{tv("wbv.error.shard", { shard: failure.shard })}</span>}
        {failure.error_code && (
          <span className="nd-fail__code">
            {tv("wbv.error.code")}：{failure.error_code}
          </span>
        )}
        {text && (
          <button
            type="button"
            className="nd-btn nd-btn--sm"
            data-testid={`failure-copy-${index}`}
            onClick={copy}
          >
            {copied ? tv("wbv.error.copied") : tv("wbv.error.copy")}
          </button>
        )}
      </div>
      {sampleCode && (
        <div className="nd-fail__why" data-testid={`failure-why-${index}`}>
          {describeIssue(sampleCode, "", wp)}
        </div>
      )}
      {text ? (
        <pre
          className="nd-fail__body"
          data-testid={`failure-body-${index}`}
          data-collapsed={collapsed ? "true" : "false"}
          style={{
            margin: 0,
            whiteSpace: "pre-wrap",
            overflowWrap: "anywhere",
            fontSize: 12,
            fontFamily: "ui-monospace, monospace",
            color: "var(--danger)",
            maxHeight: collapsed ? `${FOLD_LINES * 1.4}em` : undefined,
            overflow: collapsed ? "hidden" : undefined,
          }}
        >
          {text}
        </pre>
      ) : (
        <div className="nd-empty">{tv("wbv.error.none")}</div>
      )}
      {long && (
        <button
          type="button"
          className="nd-link"
          data-testid={`failure-toggle-${index}`}
          onClick={() => setExpanded((v) => !v)}
        >
          {expanded ? tv("wbv.error.collapse") : tv("wbv.error.expand")}
        </button>
      )}
    </div>
  );
}

export function FailureSection({ run }: { run: AggregatedRun | null }) {
  const tv = useVisibleT();
  if (!run || !REASON_STATUSES.has(run.status) || run.failures.length === 0) return null;
  return (
    <section className="nd-sec" data-testid="failure-section">
      <h4 className="nd-sec__title">
        {tv(run.status === "SKIPPED" ? "wbv.error.titleSkipped" : "wbv.error.title")}
        {run.failures.length > 1 && <span className="nd-sec__count">{run.failures.length}</span>}
      </h4>
      {run.failures.map((f, i) => (
        <FailureItem key={f.node_id || i} failure={f} index={i} />
      ))}
    </section>
  );
}
