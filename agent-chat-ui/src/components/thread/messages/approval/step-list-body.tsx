import { useState } from "react";
import { ChevronRight, AlertTriangle } from "lucide-react";
import { RunnerInfo, RunnerInputs, RunnerPlan, RunnerStep } from "@/lib/params-review-interrupt";
import { useT } from "@/i18n";
import { useCompareT } from "@/i18n/compare";
import { cn } from "@/lib/utils";
import { useToolRegistrySnapshot } from "@/lib/tool-registry/useToolRegistry";
import { formatToolLabel } from "./tool-labels";

function fmtVal(v: unknown): string {
  if (v === null || v === undefined) return "—";
  if (typeof v === "object") return JSON.stringify(v);
  return String(v); // booleans → "true"/"false", matching ToolParamRow
}

function ParamChips({ params }: { params: Record<string, unknown> }) {
  const t = useT();
  const entries = Object.entries(params);
  if (entries.length === 0)
    return (
      <span className="text-[12px] text-fg-subtle">{t("approval.noParams")}</span>
    );
  return (
    <div className="flex flex-wrap gap-1">
      {entries.map(([k, v]) => (
        <span
          key={k}
          className="rounded bg-muted px-1.5 py-0.5 font-mono text-[11.5px] text-secondary-foreground"
        >
          <span className="text-fg-subtle">{k}</span>
          <span className="mx-0.5 text-fg-subtle">=</span>
          <span className="text-foreground">{fmtVal(v)}</span>
        </span>
      ))}
    </div>
  );
}

/** A single collapsible runner step. Invalid steps auto-open and flag a block. */
function StepRow({ step, index }: { step: RunnerStep; index: number }) {
  const t = useT();
  useToolRegistrySnapshot();
  const valid = step.valid !== false;
  const [open, setOpen] = useState(!valid);
  const params = step.display_params ?? {};
  const count = Object.keys(params).length;
  return (
    <div
      className={cn(
        "overflow-hidden rounded-lg border bg-card",
        valid ? "border-line" : "border-[#e6b8ab]",
      )}
    >
      <button
        type="button"
        onClick={() => setOpen((p) => !p)}
        className="flex w-full items-center gap-2.5 px-3 py-2 text-left hover:bg-background"
      >
        <ChevronRight
          className={cn(
            "size-3 shrink-0 text-fg-subtle transition-transform",
            open && "rotate-90",
          )}
        />
        <span className="font-mono text-[11px] text-fg-subtle">{index + 1}</span>
        <span className="rounded-md bg-primary px-2 py-0.5 font-mono text-[11px] font-medium text-card">
          {formatToolLabel(step.tool, t)}
        </span>
        <span className="text-[13px] text-fg-subtle">
          {count === 0 ? t("approval.allDefaults") : t("approval.adjustedCount", { count })}
        </span>
        {!valid && (
          <span className="ml-auto flex items-center gap-1 text-[12px] text-destructive">
            <AlertTriangle className="size-3.5" /> {t("approval.stepBlocks")}
          </span>
        )}
      </button>
      {open && (
        <div className="border-t border-line bg-background px-3 py-2.5">
          <ParamChips params={params} />
          {!valid &&
            (step.errors ?? []).map((e) => (
              <p key={e.field} className="mt-2 text-[12px] text-destructive">
                <span className="font-mono">{e.field}</span>: {e.message}
              </p>
            ))}
        </div>
      )}
    </div>
  );
}

/** A preflight warning as text: its code and message when it has them. */
function warningText(w: unknown, colon: string): string {
  if (typeof w === "string") return w;
  if (w && typeof w === "object") {
    const { code, message } = w as { code?: unknown; message?: unknown };
    const parts = [code, message].filter((x): x is string => typeof x === "string" && x !== "");
    if (parts.length > 0) return parts.join(colon);
  }
  return JSON.stringify(w);
}

function InputsBlock({ inputs }: { inputs?: RunnerInputs | null }) {
  const t = useT();
  const [expanded, setExpanded] = useState(false);
  if (!inputs) return null;
  // Keep the library and annotation visible when a long data list is folded.
  const groups = [
    { key: "fasta" as const, label: t("approval.inputs.fasta"), ...inputs.fasta },
    { key: "annotation" as const, label: t("approval.inputs.annotation"), ...inputs.annotation },
    { key: "data" as const, label: t("approval.inputs.data"), ...inputs.data },
  ];
  const totalVisible = groups.reduce((sum, group) => sum + group.paths.length + (group.locations?.length ?? 0), 0);
  const totalCount = groups.reduce((sum, group) => sum + group.count, 0);
  if (totalCount === 0) return null;
  let slots = expanded ? totalVisible : 5;
  return (
    <section className="rounded-lg border border-line bg-card px-3 py-2 text-[12px]" data-testid="runner-inputs">
      <p className="font-medium text-secondary-foreground">{t("approval.inputs.title")}</p>
      {groups.map((group) => {
        const items = [...group.paths.map((path) => ({ kind: "workspace" as const, path })),
          ...(group.locations ?? [])];
        const shown = items.slice(0, slots);
        slots -= shown.length;
        const unavailable = Math.max(0, group.count - items.length);
        if (shown.length === 0 && unavailable === 0) return null;
        return (
          <div key={group.key} className="mt-1">
            <p className="text-fg-subtle">{group.label} · {group.count}</p>
            {shown.map(({ kind, path }, index) => (
              <p key={`${index}:${path}`} className="break-all text-secondary-foreground">
                {(kind === "shared" || kind === "unknown") &&
                  <span className="mr-1 text-fg-subtle">{t(kind === "shared" ? "approval.inputs.shared" : "approval.inputs.unknown")}</span>}
                <span className="font-mono">{path}</span>
              </p>
            ))}
            {unavailable > 0 && <p className="text-fg-subtle">{t("approval.inputs.unavailable", { count: unavailable })}</p>}
          </div>
        );
      })}
      {totalVisible > 5 && (
        <button type="button" aria-expanded={expanded} onClick={() => setExpanded((value) => !value)}
          className="mt-1 text-primary underline">
          {expanded ? t("approval.inputs.less") : t("approval.inputs.more", { count: totalVisible - 5 })}
        </button>
      )}
    </section>
  );
}

/** One graph's plan on a multi-graph start card: its steps, the inputs the run
 *  would wire by itself, and the preflight's warnings. */
function PlanBlock({ plan }: { plan: RunnerPlan }) {
  const ct = useCompareT();
  const implicit = plan.execution_plan?.implicit_dependencies ?? [];
  const warnings = plan.semantic_warnings ?? [];
  return (
    <section data-testid="runner-plan" data-tab-id={plan.tab_id} className="flex flex-col gap-2">
      <h4 className="text-[13px] font-medium text-secondary-foreground">
        {ct("compare.plan.head", { title: plan.title || plan.tab_id, count: plan.steps.length })}
      </h4>
      <InputsBlock inputs={plan.inputs} />
      {plan.steps.map((s, i) => (
        <StepRow key={s.node_id ?? s.id ?? i} step={s} index={i} />
      ))}
      {implicit.length > 0 && (
        <div data-testid="runner-plan-implicit" className="text-[12px] text-secondary-foreground">
          <p className="text-fg-subtle">{ct("compare.plan.implicit")}</p>
          {implicit.map((d, i) => (
            <p key={i} className="font-mono text-[11.5px]">
              {d.from} → {d.to}{d.reason ? `${ct("compare.colon")}${d.reason}` : ""}
            </p>
          ))}
        </div>
      )}
      {warnings.length > 0 && (
        <div data-testid="runner-plan-warnings" className="text-[12px] text-secondary-foreground">
          <p className="text-fg-subtle">{ct("compare.plan.warnings")}</p>
          {warnings.map((w, i) => (
            <p key={i}>{warningText(w, ct("compare.colon"))}</p>
          ))}
        </div>
      )}
    </section>
  );
}

/** Shared body for runner approvals (run_draft / run_dag) — a collapsible list
 *  of the steps that will execute (in order), each with tool + params + block
 *  warning. One renderer for all runners; a new runner needs no new body. */
export function StepListBody({ info }: { info: RunnerInfo }) {
  const t = useT();
  const steps = info.steps ?? [];
  const ct = useCompareT();
  // A multi-graph start carries one plan per graph; an older card has only `steps`.
  if (info.plans && info.plans.length > 0)
    return (
      <div className="flex flex-col gap-4" data-testid="runner-plans" aria-label={ct("compare.plan.title")}>
        {info.plans.map((p) => (
          <PlanBlock key={p.tab_id} plan={p} />
        ))}
      </div>
    );
  return (
    <div className="flex flex-col gap-2">
      <InputsBlock inputs={info.inputs} />
      {steps.length === 0 && (
        <p className="text-[13.5px] leading-snug text-secondary-foreground">
          {t("approval.noSteps")}
        </p>
      )}
      {steps.map((s, i) => (
        <StepRow key={s.node_id ?? s.id ?? i} step={s} index={i} />
      ))}
    </div>
  );
}
