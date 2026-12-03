import { useState, ReactNode } from "react";
import { Interrupt } from "@langchain/langgraph-sdk";
import { useStreamContext } from "@/providers/Stream";
import { Button } from "@/components/ui/button";
import { useT, type TranslationKey, type Translator } from "@/i18n";
import { useSettingsPresetsT, type SettingsPresetsT } from "@/i18n/settings-presets";
import { ApprovalInterruptValue } from "@/lib/params-review-interrupt";
import { cn } from "@/lib/utils";
import { formatToolLabel, resolvePermissionToolDisplay } from "./tool-labels";
import { DeleteBody } from "./delete-body";
import { SubmitBody } from "./submit-body";
import { PermissionBody } from "./permission-body";
import { StepListBody } from "./step-list-body";
import { RegisterToolpackBody } from "./register-toolpack-body";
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

const PIPELINE_LABELS: Record<string, TranslationKey> = {
  submit_pipeline: "approval.pipeline.topdown",
  submit_ic_pipeline: "approval.pipeline.ic",
};

// Runner approvals share one header rule + one body (StepListBody). A new
// runner only needs adding its action here + a backend steps-provider.
const RUNNER_ACTIONS = new Set(["run_workflow"]);

// A cancel stops a run; it must never read as one. Older payloads carried the
// cancel under action "run_workflow", so `cancel_target` alone also counts.
function isCancel(iv: ApprovalInterruptValue): boolean {
  return iv.action === "cancel_workflow" || iv.cancel_target != null;
}

function CodeChip({ children }: { children: ReactNode }) {
  return (
    <span className="rounded-md bg-muted px-1.5 py-0.5 font-mono text-[12.5px] text-foreground">
      {children}
    </span>
  );
}

function deriveHeader(iv: ApprovalInterruptValue, t: Translator): HeaderSpec {
  const neutralBadge = "text-fg-muted bg-secondary";
  const neutralHead = "bg-background";

  if (iv.action === "delete" && iv.delete_target) {
    return {
      badge: t("common.delete"),
      badgeClass: "text-destructive bg-[#f3ddd6]",
      headClass: "bg-[#faece8]",
      title: (
        <>
          {t("approval.deleteNodeTitle")}{" "}
          <CodeChip>{iv.delete_target.node_id}</CodeChip>
        </>
      ),
      confirmLabel: t("approval.confirmDelete"),
      confirmVariant: "destructive",
      hint: t("approval.hint.immediate"),
    };
  }

  if (iv.action === "submit") {
    const tool = iv.tool_names[0] ?? "";
    const pipeline = t(PIPELINE_LABELS[tool] ?? "approval.pipeline.generic");
    const count = iv.params_reviews?.length ?? 0;
    return {
      badge: t("approval.badge.run"),
      badgeClass: neutralBadge,
      headClass: neutralHead,
      title:
        count > 0
          ? t("approval.title.runPipelineWithCount", { pipeline, count })
          : t("approval.title.runPipeline", { pipeline }),
      confirmLabel: t("approval.confirm.approveRun"),
      confirmVariant: "brand",
      hint: t("approval.hint.newTask"),
    };
  }

  if (isCancel(iv)) {
    const target = iv.cancel_target?.target;
    const id = iv.cancel_target?.id;
    const key: TranslationKey =
      target === "node"
        ? "approval.title.cancelNode"
        : target === "job_group"
          ? "approval.title.cancelJobGroup"
          : "approval.title.cancelRun";
    return {
      badge: t("approval.badge.stop"),
      badgeClass: "text-destructive bg-[#f3ddd6]",
      headClass: "bg-[#faece8]",
      title:
        id && key !== "approval.title.cancelRun" ? (
          <>
            {t(key)} <CodeChip>{id}</CodeChip>
          </>
        ) : (
          t("approval.title.cancelRun")
        ),
      confirmLabel: t("approval.confirm.approveStop"),
      confirmVariant: "destructive",
      hint: t("approval.hint.cancel"),
    };
  }

  if (RUNNER_ACTIONS.has(iv.action)) {
    const count = iv.runner?.steps?.length ?? 0;
    return {
      badge: t("approval.badge.run"),
      badgeClass: neutralBadge,
      headClass: neutralHead,
      title:
        count > 0
          ? t("approval.title.runWorkflowWithCount", { count })
          : t("approval.title.runWorkflow"),
      confirmLabel: t("approval.confirm.approveRun"),
      confirmVariant: "brand",
      hint: t("approval.hint.task"),
    };
  }

  if (iv.action === "register_toolpack") {
    const name = iv.toolpack?.label || iv.toolpack?.name;
    return {
      badge: t("approval.badge.register"),
      badgeClass: neutralBadge,
      headClass: neutralHead,
      title: name
        ? t("approval.title.registerTool", { name })
        : t("approval.title.registerToolGeneric"),
      confirmLabel: t("approval.confirm.approveRegister"),
      confirmVariant: "brand",
      hint: t("approval.hint.allConversations"),
    };
  }

  // permission / unknown — generic
  const tool = iv.permission?.tool ?? iv.tool_names[0];
  const display = resolvePermissionToolDisplay(tool, t);
  return {
    badge: t("approval.badge.authorize"),
    badgeClass: neutralBadge,
    headClass: neutralHead,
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
}

// edit_workflow with a save_template op: a dedicated issuing card, never the generic permission one.
function presetHeader(info: PresetIssuance, t: SettingsPresetsT): HeaderSpec {
  return {
    badge: t("presets.approval.badge"),
    badgeClass: "text-fg-muted bg-secondary",
    headClass: "bg-background",
    title: t("presets.approval.title", { label: info.label }),
    confirmLabel: t("presets.approval.confirm"),
    confirmVariant: "brand",
    hint: t("presets.approval.hint"),
  };
}

function CancelBody({ iv }: { iv: ApprovalInterruptValue }) {
  const t = useT();
  const target = iv.cancel_target?.target;
  const scope =
    target === "node"
      ? t("approval.cancel.scopeNode")
      : target === "job_group"
        ? t("approval.cancel.scopeJobGroup")
        : null;
  if (!scope) return null;
  return (
    <p className="text-[13.5px] leading-snug text-secondary-foreground">
      <span className="text-fg-subtle">{t("approval.cancel.scope")}</span>{" "}
      {scope}
    </p>
  );
}

function ApprovalBody({ iv }: { iv: ApprovalInterruptValue }) {
  const preset = presetIssuanceOf(iv);
  if (preset) {
    return <PresetIssuanceBody info={preset} />;
  }
  if (isCancel(iv)) {
    return <CancelBody iv={iv} />;
  }
  if (iv.action === "delete" && iv.delete_target) {
    return <DeleteBody target={iv.delete_target} />;
  }
  if (iv.action === "submit" && (iv.params_reviews?.length ?? 0) > 0) {
    return <SubmitBody reviews={iv.params_reviews!} />;
  }
  if (RUNNER_ACTIONS.has(iv.action) && iv.runner) {
    return <StepListBody info={iv.runner} />;
  }
  if (iv.action === "register_toolpack") {
    // Never the backend's reason: it is not in the viewer's language.
    return iv.toolpack ? (
      <RegisterToolpackBody info={iv.toolpack} />
    ) : (
      <PermissionBody params={iv.params} />
    );
  }
  // Fallback for any action with no structured detail.
  return (
    <PermissionBody
      tool={iv.permission?.tool ?? iv.tool_names[0]}
      params={iv.params}
      reason={iv.permission?.reason ?? iv.rationale}
      category={iv.permission?.category}
      code={iv.permission?.code}
      args={iv.permission?.args}
    />
  );
}

/**
 * Permission-gated run/delete confirmation, rendered flush on top of the
 * composer (shares its surface). Adapts header, body and confirm button to the
 * interrupt's `action`; approve/reject resume the graph via the HITL channel.
 */
export function ApprovalForm({
  interrupt,
  threadId: _threadId,
}: {
  interrupt: Interrupt<ApprovalInterruptValue>;
  threadId?: string | null;
}) {
  const t = useT();
  const tp = useSettingsPresetsT();
  const stream = useStreamContext();
  const [isSubmitting, setIsSubmitting] = useState(false);

  const iv = interrupt.value;
  if (!iv) return null;

  const preset = presetIssuanceOf(iv);
  const head = preset ? presetHeader(preset, tp) : deriveHeader(iv, t);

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
      <div className="border-t border-line px-4 py-3">
        <ApprovalBody iv={iv} />
      </div>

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
