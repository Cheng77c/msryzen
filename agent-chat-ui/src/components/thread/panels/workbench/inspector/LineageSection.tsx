// LineageSection — which step's which run produced this step's inputs
// (design §12.1).
//
// Walks up the same record the 输入 tab reads: each step's resolved inputs
// name the upstream step they came from, and that step's own run is the
// version those files belong to. An input with no upstream step is an
// external dataset, which ends that branch of the walk.
"use client";

import React, { useMemo } from "react";

import { useT } from "@/i18n";
import { useNodeDetailT } from "@/i18n/node-detail";
import { StatusChip } from "./NodeSummary";

import type { NodeRunInfo } from "../../bottom-up/hooks/useDagTabStatus";

type Ancestor = {
  stepId: string;
  tool: string | null;
  nodeId: string | null;
  status: string | null;
  files: string[];
  depth: number;
};

/** Breadth-first up the resolved-input links, each step reported once. */
export function ancestryOf(
  stepId: string | null,
  runByStep: ReadonlyMap<string, NodeRunInfo>,
): Ancestor[] {
  if (!stepId) return [];
  const out: Ancestor[] = [];
  const seen = new Set<string>([stepId]);
  let frontier = [stepId];
  let depth = 0;
  while (frontier.length > 0) {
    const next: string[] = [];
    for (const id of frontier) {
      for (const ri of runByStep.get(id)?.resolved_inputs ?? []) {
        const source = ri.source_step_id;
        if (!source || seen.has(source)) continue;
        seen.add(source);
        const run = runByStep.get(source) ?? null;
        out.push({
          stepId: source,
          tool: ri.source_tool,
          nodeId: run?.node_id ?? null,
          status: run?.status ?? null,
          files: ri.files,
          depth,
        });
        next.push(source);
      }
    }
    frontier = next;
    depth += 1;
  }
  return out;
}

export function LineageSection({
  stepId,
  runByStep,
  resolveLabel = (tool) => tool,
  onSelectStep,
}: {
  stepId: string | null;
  runByStep: ReadonlyMap<string, NodeRunInfo>;
  /** A tool id → the name the reader knows it by. */
  resolveLabel?: (tool: string) => string;
  /** Select the step a row names. */
  onSelectStep?: (stepId: string) => void;
}) {
  const t = useT();
  const nd = useNodeDetailT();
  const ancestors = useMemo(
    () => ancestryOf(stepId, runByStep),
    [stepId, runByStep],
  );
  const hasRun = stepId ? runByStep.has(stepId) : false;

  return (
    <section className="nd-sec bu-lineage" data-testid="lineage-section">
      <h4 className="nd-sec__title">{nd("nd.overview.lineage")}</h4>
      {ancestors.length === 0 ? (
        <div className="nd-empty" data-testid="lineage-empty">
          {hasRun ? nd("nd.lineage.notRecorded") : t("workbench.lineage.empty")}
        </div>
      ) : (
        <div className="nd-lineage">
          {ancestors.map((a) => {
            const name = a.tool ? resolveLabel(a.tool) : a.stepId;
            return (
              <div
                key={a.stepId}
                className="nd-lineage__row"
                data-testid={`lineage-row-${a.stepId}`}
                style={{ paddingLeft: a.depth * 14 }}
              >
                <button
                  type="button"
                  className="nd-lineage__step"
                  title={nd("nd.goToStep", { name })}
                  onClick={() => onSelectStep?.(a.stepId)}
                >
                  {name}
                </button>
                {a.tool && a.tool !== name && <span className="nd-lineage__tool">{a.tool}</span>}
                {a.nodeId ? (
                  <>
                    <StatusChip status={a.status} />
                    <code className="nd-lineage__id" title={a.nodeId}>{a.nodeId}</code>
                  </>
                ) : (
                  <span className="nd-empty">{t("workbench.notRunYet")}</span>
                )}
                {a.files.length > 0 && (
                  <span className="nd-lineage__files" title={a.files.join("\n")}>
                    {a.files
                      .map((f) => f.split("/").pop() || f)
                      .join(t("common.listSeparator"))}
                  </span>
                )}
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
