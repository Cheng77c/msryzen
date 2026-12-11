import { useState, ReactNode } from "react";
import { Interrupt } from "@langchain/langgraph-sdk";
import { useStreamContext } from "@/providers/Stream";
import { useToolRegistrySnapshot } from "@/lib/tool-registry/useToolRegistry";
import { Button } from "@/components/ui/button";
import { useT, type TranslationKey, type Translator } from "@/i18n";
import { useSettingsPresetsT, type SettingsPresetsT } from "@/i18n/settings-presets";
import { ApprovalInterruptValue } from "@/lib/params-review-interrupt";
import { cn } from "@/lib/utils";
import { resolvePermissionToolDisplay } from "./tool-labels";
import { PermissionBody } from "./permission-body";
import { StepListBody } from "./step-list-body";
import { RegisterToolpackBody } from "./register-toolpack-body";
import { WorkflowEditBody } from "./WorkflowEditBody";
import { PresetIssuanceBody } from "@/components/settings/presets/PresetIssuanceBody";
import { presetIssuanceOf, type PresetIssuance } from "@/components/settings/presets/presets-api";

type ConfirmVariant = "destructive" | "brand" | "default";

interface HeaderSpec {
  badge: string;
  badgeClass: string;
  headClass: string;
  title: ReactNode;
  confirmLabel: string;
  confirmVariant: ConfirmVariant;
  hint?: string;
}

const NEUTRAL_BADGE = "text-fg-muted bg-secondary";
const NEUTRAL_HEAD = "bg-background";
const DESTRUCTIVE_BADGE = "text-destructive bg-[#f3ddd6]";
const DESTRUCTIVE_HEAD = "bg-[#faece8]";

// Runner approvals share one header rule + one body (StepListBody). A new
// runner only needs adding its action here + a backend steps-provider.
const RUNNER_ACTIONS = new Set(["run_workflow"]);

// A cancel stops a run; it must never read as one. Older payloads carried the
// cancel under action "run_workflow", so `cancel_target` alone also counts.
const isCancel = (iv: ApprovalInterruptValue): boolean =>
  iv.action === "cancel_workflow" || iv.cancel_target != null;

type CodeChipProps = { children: ReactNode };

function CodeChip(props: CodeChipProps) {
  return (
    <span className="rounded-md bg-muted px-1.5 py-0.5 font-mono text-[12.5px] text-foreground">
      {props.children}
    </span>
  );
}

const resolveCancelTitleKey = (target: string | null | undefined): TranslationKey => {
  if (target === "node") return "approval.title.cancelNode";
  if (target === "job_group") return "approval.title.cancelJobGroup";
  return "approval.title.cancelRun";
};

const cancelHeader = (iv: ApprovalInterruptValue, t: Translator): HeaderSpec => {
  const target = iv.cancel_target?.target;
  const id = iv.cancel_target?.id;
  const key = resolveCancelTitleKey(target);
  const title: ReactNode =
    id && key !== "approval.title.cancelRun" ? (
      <>
        {t(key)} <CodeChip>{id}</CodeChip>
      </>
    ) : (
      t("approval.title.cancelRun")
    );
  return {
    badge: t("approval.badge.stop"),
    badgeClass: DESTRUCTIVE_BADGE,
    headClass: DESTRUCTIVE_HEAD,
    title,
    confirmLabel: t("approval.confirm.approveStop"),
    confirmVariant: "destructive",
    hint: t("approval.hint.cancel"),
  };
};

const workflowEditHeader = (iv: ApprovalInterruptValue, t: Translator): HeaderSpec => {
  const ops = iv.workflow_edit?.ops ?? [];
  const destructive = ops.some((item) => item.op === "remove_step");
  const title =
    ops.length > 0
      ? t("approval.title.editWorkflowWithCount", { count: ops.length })
      : t("approval.title.editWorkflow");
  return {
    badge: t("approval.badge.edit"),
    badgeClass: destructive ? DESTRUCTIVE_BADGE : NEUTRAL_BADGE,
    headClass: destructive ? DESTRUCTIVE_HEAD : NEUTRAL_HEAD,
    title,
    confirmLabel: t("approval.confirm.approveEdit"),
    confirmVariant: destructive ? "destructive" : "brand",
    hint: t("approval.hint.editWorkflow"),
  };
};

const runnerHeader = (iv: ApprovalInterruptValue, t: Translator): HeaderSpec => {
  const count = iv.runner?.steps?.length ?? 0;
  return {
    badge: t("approval.badge.run"),
    badgeClass: NEUTRAL_BADGE,
    headClass: NEUTRAL_HEAD,
    title:
      count > 0
        ? t("approval.title.runWorkflowWithCount", { count })
        : t("approval.title.runWorkflow"),
    confirmLabel: t("approval.confirm.approveRun"),
    confirmVariant: "brand",
    hint: t("approval.hint.task"),
  };
};

const registerToolpackHeader = (iv: ApprovalInterruptValue, t: Translator): HeaderSpec => {
  const name = iv.toolpack?.label || iv.toolpack?.name;
  return {
    badge: t("approval.badge.register"),
    badgeClass: NEUTRAL_BADGE,
    headClass: NEUTRAL_HEAD,
    title: name
      ? t("approval.title.registerTool", { name })
      : t("approval.title.registerToolGeneric"),
    confirmLabel: t("approval.confirm.approveRegister"),
    confirmVariant: "brand",
    hint: t("approval.hint.allConversations"),
  };
};

const permissionHeader = (iv: ApprovalInterruptValue, t: Translator): HeaderSpec => {
  const tool = iv.permission?.tool ?? iv.tool_names[0];
  const display = resolvePermissionToolDisplay(tool, t);
  return {
    badge: t("approval.badge.authorize"),
    badgeClass: NEUTRAL_BADGE,
    headClass: NEUTRAL_HEAD,
    title: display.isVerbPhrase ? (
      display.label
    ) : (
      <>
        {t("approval.title.requestRun")} {display.label}
      </>
    ),
    confirmLabel: t("approval.confirm.approve"),
    confirmVariant: "default",
  };
};

const deriveHeader = (iv: ApprovalInterruptValue, t: Translator): HeaderSpec => {
  if (isCancel(iv)) return cancelHeader(iv, t);
  if (iv.action === "edit_workflow") return workflowEditHeader(iv, t);
  if (RUNNER_ACTIONS.has(iv.action)) return runnerHeader(iv, t);
  if (iv.action === "register_toolpack") return registerToolpackHeader(iv, t);
  return permissionHeader(iv, t);
};

// edit_workflow with a save_template op: a dedicated issuing card, never the generic permission one.
const presetHeader = (info: PresetIssuance, t: SettingsPresetsT): HeaderSpec => ({
  badge: t("presets.approval.badge"),
  badgeClass: NEUTRAL_BADGE,
  headClass: NEUTRAL_HEAD,
  title: t("presets.approval.title", { label: info.label }),
  confirmLabel: t("presets.approval.confirm"),
  confirmVariant: "brand",
  hint: t("presets.approval.hint"),
});

const resolveCancelScope = (target: string | null | undefined, t: Translator): string => {
  if (target === "node") return t("approval.cancel.scopeNode");
  if (target === "job_group") return t("approval.cancel.scopeJobGroup");
  return t("approval.cancel.scopeWholeGraph");
};

type CancelBodyProps = { iv: ApprovalInterruptValue };

function CancelBody(props: CancelBodyProps) {
  const { iv } = props;
  const t = useT();
  const target = iv.cancel_target?.target;
  const id = iv.cancel_target?.id;
  const scope = resolveCancelScope(target, t);
  const showTargetIdInBody = Boolean(id) && target !== "node" && target !== "job_group";

  return (
    <div className="flex flex-col gap-1 text-[13.5px] leading-snug text-secondary-foreground">
      <p>
        <span className="text-fg-subtle">{t("approval.cancel.scope")}</span>{" "}
        {scope}
      </p>
      {showTargetIdInBody && id && (
        <p>
          <span className="text-fg-subtle">{t("approval.cancel.targetId")}</span>{" "}
          <CodeChip>{id}</CodeChip>
        </p>
      )}
    </div>
  );
}

const renderApprovalBody = (iv: ApprovalInterruptValue): ReactNode => {
  const preset = presetIssuanceOf(iv);
  if (preset) return <PresetIssuanceBody info={preset} />;
  if (isCancel(iv)) return <CancelBody iv={iv} />;
  if (iv.action === "edit_workflow") {
    return <WorkflowEditBody info={iv.workflow_edit} />;
  }
  if (RUNNER_ACTIONS.has(iv.action) && iv.runner) {
    return <StepListBody info={iv.runner} />;
  }
  if (iv.action === "register_toolpack") {
    // Never pass the backend's reason: it is not in the viewer's language.
    return iv.toolpack ? (
      <RegisterToolpackBody info={iv.toolpack} />
    ) : (
      <PermissionBody tool={iv.tool_names[0]} params={iv.params} />
    );
  }
  return (
    <PermissionBody
      tool={iv.permission?.tool ?? iv.tool_names[0]}
      params={iv.params}
      reason={iv.permission?.reason ?? iv.rationale}
      category={iv.permission?.category}
      code={iv.permission?.code}
      args={iv.permission?.args}
      bash={iv.bash}
    />
  );
};

type ApprovalFormProps = {
  interrupt: Interrupt<ApprovalInterruptValue>;
  threadId?: string | null;
};

/**
 * Permission-gated confirmation rendered flush on top of the composer.
 * Adapts header, body and confirm button to the interrupt's `action`;
 * approve/reject resume the graph via the HITL channel.
 */
export function ApprovalForm(props: ApprovalFormProps) {
  const { interrupt } = props;
  const t = useT();
  const tp = useSettingsPresetsT();
  const stream = useStreamContext();
  useToolRegistrySnapshot();
  const [isSubmitting, setIsSubmitting] = useState(false);

  const iv = interrupt.value;
  if (!iv) return null;

  const preset = presetIssuanceOf(iv);
  const head = preset ? presetHeader(preset, tp) : deriveHeader(iv, t);
  const body = renderApprovalBody(iv);

  const resume = (approved: boolean) => {
    setIsSubmitting(true);
    stream.submit(
      {},
      { command: { resume: { approved, approval_id: iv.approval_id } } },
    );
  };

  return (
    <div className="animate-in fade-in-0 slide-in-from-bottom-1 overflow-hidden rounded-t-2xl border-b border-line duration-200">
      {/* Header */}
      <div className={cn("flex items-center gap-2.5 px-4 py-3", head.headClass)}>
        <span
          className={cn(
            "rounded-full px-2.5 py-0.5 text-[11px] font-medium tracking-[0.08em] uppercase",
            head.badgeClass,
          )}
        >
          {head.badge}
        </span>
        <span className="text-[14px] font-medium text-foreground">
          {head.title}
        </span>
      </div>

      {/* Body */}
      {body != null && (
        <div
          data-testid="approval-body"
          className="border-t border-line px-4 py-3"
        >
          {body}
        </div>
      )}

      {/* Actions */}
      <div className="flex items-center justify-between gap-3 border-t border-line px-4 py-2.5">
        <span className="text-[12px] text-fg-subtle">{head.hint ?? ""}</span>
        <div className="flex items-center gap-2">
          <Button
            variant="outline"
            size="sm"
            disabled={isSubmitting}
            onClick={() => resume(false)}
            className="rounded-lg"
          >
            {t("approval.reject")}
          </Button>
          <Button
            data-testid="approval-approve"
            variant={head.confirmVariant}
            size="sm"
            disabled={isSubmitting}
            onClick={() => resume(true)}
            className="rounded-lg"
          >
            {isSubmitting ? t("approval.submitting") : head.confirmLabel}
          </Button>
        </div>
      </div>
    </div>
  );
}
