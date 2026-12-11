import { AlertTriangle } from "lucide-react";
import { useT, type TranslationKey, type Translator } from "@/i18n";
import type {
  WorkflowEditInfo,
  WorkflowEditOp,
  WorkflowEditPreflightIssue,
} from "@/lib/params-review-interrupt";
import { cn } from "@/lib/utils";
import { useToolRegistrySnapshot } from "@/lib/tool-registry/useToolRegistry";
import { formatToolLabel } from "./tool-labels";

type WorkflowEditBodyProps = {
  info?: WorkflowEditInfo | null;
};

type FormattedOp = {
  label: string;
  detail: string | null;
  destructive: boolean;
};

const OP_LABEL_KEYS: Record<string, TranslationKey> = {
  remove_step: "approval.workflowEdit.op.removeStep",
  add_step: "approval.workflowEdit.op.addStep",
  set_params: "approval.workflowEdit.op.setParams",
  connect: "approval.workflowEdit.op.connect",
  disconnect: "approval.workflowEdit.op.disconnect",
  fork_step: "approval.workflowEdit.op.forkStep",
  load_template: "approval.workflowEdit.op.loadTemplate",
  save_template: "approval.workflowEdit.op.saveTemplate",
  clone_tab: "approval.workflowEdit.op.cloneTab",
  set_map_over: "approval.workflowEdit.op.setMapOver",
  bind_input: "approval.workflowEdit.op.bindInput",
  propose_samples: "approval.workflowEdit.op.proposeSamples",
  withdraw_samples: "approval.workflowEdit.op.withdrawSamples",
  set_samples: "approval.workflowEdit.op.setSamples",
};

type DetailFormatter = (op: WorkflowEditOp, t: Translator) => string | null;

const formatEdgeDetail: DetailFormatter = (op) =>
  op.from && op.to ? `${op.from} → ${op.to}` : null;

const formatAddStepDetail: DetailFormatter = (op, t) => {
  if (!op.step_id) return null;
  const toolLabel = op.tool ? formatToolLabel(op.tool, t) : null;
  return toolLabel ? `${op.step_id} (${toolLabel})` : op.step_id;
};

const formatSetParamsDetail: DetailFormatter = (op) => {
  if (!op.step_id) return null;
  const changed = op.changed ?? [];
  return changed.length > 0 ? `${op.step_id} (${changed.join(", ")})` : op.step_id;
};

const formatForkDetail: DetailFormatter = (op) =>
  op.forked_from && op.step_id ? `${op.forked_from} → ${op.step_id}` : (op.step_id ?? null);

const formatBindDetail: DetailFormatter = (op) => {
  if (!op.step_id) return null;
  return op.role ? `${op.step_id}.${op.role}` : op.step_id;
};

const DETAIL_FORMATTERS: Record<string, DetailFormatter> = {
  connect: formatEdgeDetail,
  disconnect: formatEdgeDetail,
  add_step: formatAddStepDetail,
  set_params: formatSetParamsDetail,
  fork_step: formatForkDetail,
  bind_input: formatBindDetail,
};

const fallbackOpDetail = (op: WorkflowEditOp): string | null =>
  op.step_id ??
  op.template_id ??
  op.manifest_id ??
  op.name ??
  op.source_tab_id ??
  null;

const resolveOpDetail = (op: WorkflowEditOp, t: Translator): string | null => {
  const formatter = DETAIL_FORMATTERS[op.op];
  return formatter ? formatter(op, t) : fallbackOpDetail(op);
};

const formatWorkflowOp = (op: WorkflowEditOp, t: Translator): FormattedOp => {
  let key: TranslationKey = OP_LABEL_KEYS[op.op] ?? "approval.workflowEdit.op.generic";
  if (op.op === "pin_run") {
    key = op.pinned ? "approval.workflowEdit.op.pinRun" : "approval.workflowEdit.op.unpinRun";
  }
  return {
    label: t(key),
    detail: resolveOpDetail(op, t),
    destructive: op.op === "remove_step",
  };
};

const formatPreflightIssue = (issue: string | WorkflowEditPreflightIssue): string => {
  if (typeof issue === "string") return issue;
  if (issue.message && issue.field) return `${issue.field}: ${issue.message}`;
  if (issue.message) return issue.message;
  if (issue.code) return issue.code;
  return JSON.stringify(issue);
};

type IssueListProps = {
  testId: string;
  title: string;
  items: (string | WorkflowEditPreflightIssue)[];
  tone: "error" | "warning";
};

function IssueList(props: IssueListProps) {
  const { testId, title, items, tone } = props;
  if (items.length === 0) return null;
  const isError = tone === "error";
  return (
    <div
      data-testid={testId}
      className={cn(
        "rounded-lg border px-3 py-2 text-[12.5px] leading-snug",
        isError
          ? "border-destructive/30 bg-destructive/10 text-destructive"
          : "border-amber-500/30 bg-amber-500/10 text-amber-800 dark:text-amber-200",
      )}
    >
      <p className="mb-1 flex items-center gap-1.5 font-medium">
        <AlertTriangle className="size-3.5 shrink-0" />
        <span>{title}</span>
      </p>
      <ul className="list-disc space-y-0.5 pl-4">
        {items.map((item, idx) => (
          <li key={idx} className="break-words">
            {formatPreflightIssue(item)}
          </li>
        ))}
      </ul>
    </div>
  );
}

type WorkflowMetaProps = {
  info?: WorkflowEditInfo | null;
};

const resolveTargetTab = (
  info: WorkflowEditInfo | null | undefined,
  t: Translator,
): { display: string; isCode: boolean } => {
  if (info?.new_tab) {
    return { display: t("approval.workflowEdit.newTab"), isCode: false };
  }
  if (info?.tab_id) {
    return { display: info.tab_id, isCode: true };
  }
  return { display: t("approval.workflowEdit.currentTab"), isCode: false };
};

const resolveStepDelta = (
  info: WorkflowEditInfo | null | undefined,
): { before: number; after: number } | null => {
  const beforeSteps = info?.before?.steps;
  const afterSteps = info?.after?.steps;
  if (!Array.isArray(beforeSteps) && !Array.isArray(afterSteps)) return null;
  return {
    before: Array.isArray(beforeSteps) ? beforeSteps.length : 0,
    after: Array.isArray(afterSteps) ? afterSteps.length : 0,
  };
};

function WorkflowMeta(props: WorkflowMetaProps) {
  const { info } = props;
  const t = useT();
  const tab = resolveTargetTab(info, t);
  const delta = resolveStepDelta(info);

  return (
    <dl className="grid grid-cols-[auto_1fr] items-baseline gap-x-4 gap-y-1 text-[13px] text-secondary-foreground">
      <dt className="text-fg-subtle">{t("approval.workflowEdit.targetTab")}</dt>
      <dd>
        {tab.isCode ? (
          <span className="rounded-md bg-muted px-1.5 py-0.5 font-mono text-[12px] text-foreground">
            {tab.display}
          </span>
        ) : (
          <span className="font-medium text-foreground">{tab.display}</span>
        )}
      </dd>
      {delta && (
        <>
          <dt className="text-fg-subtle">{t("approval.workflowEdit.steps")}</dt>
          <dd className="font-mono text-[12.5px] text-foreground">
            {t("approval.workflowEdit.stepsChange", delta)}
          </dd>
        </>
      )}
    </dl>
  );
}

type WorkflowOpsListProps = {
  ops: WorkflowEditOp[];
};

function WorkflowOpsList(props: WorkflowOpsListProps) {
  const { ops } = props;
  const t = useT();
  return (
    <div className="flex flex-col gap-1">
      <p className="text-[12px] font-medium text-fg-subtle">
        {t("approval.workflowEdit.changes")}
      </p>
      {ops.length === 0 ? (
        <p className="text-[13px] leading-snug text-secondary-foreground">
          {t("approval.workflowEdit.noOps")}
        </p>
      ) : (
        <ul className="flex flex-col gap-1" data-testid="workflow-edit-ops">
          {ops.map((op, index) => {
            const formatted = formatWorkflowOp(op, t);
            return (
              <li
                key={`${op.op}-${op.step_id ?? index}`}
                className="flex flex-wrap items-center gap-2 rounded-md border border-line bg-card px-2.5 py-1.5 text-[13px]"
              >
                <span
                  className={cn(
                    "rounded px-1.5 py-0.5 text-[11.5px] font-medium",
                    formatted.destructive
                      ? "bg-destructive/10 text-destructive"
                      : "bg-secondary text-secondary-foreground",
                  )}
                >
                  {formatted.label}
                </span>
                {formatted.detail && (
                  <span className="min-w-0 break-all font-mono text-[12px] text-foreground">
                    {formatted.detail}
                  </span>
                )}
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}

/** Body for non-preset `action: "edit_workflow"` approvals: target tab, step count delta,
 *  applied operations summary, and preflight warnings/errors. Never returns null. */
export function WorkflowEditBody(props: WorkflowEditBodyProps) {
  const { info } = props;
  const t = useT();
  useToolRegistrySnapshot();
  const ops = info?.ops ?? [];
  const errors = info?.preflight?.errors ?? [];
  const warnings = info?.preflight?.warnings ?? [];

  return (
    <div className="flex flex-col gap-2.5" data-testid="workflow-edit-body">
      <WorkflowMeta info={info} />
      <WorkflowOpsList ops={ops} />
      <IssueList
        testId="workflow-edit-errors"
        title={t("approval.workflowEdit.preflightErrors")}
        items={errors}
        tone="error"
      />
      <IssueList
        testId="workflow-edit-warnings"
        title={t("approval.workflowEdit.preflightWarnings")}
        items={warnings}
        tone="warning"
      />
    </div>
  );
}
