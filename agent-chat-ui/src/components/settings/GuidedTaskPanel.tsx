"use client";

import React, { useState } from "react";
import { ExternalLink } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { useToolSetupT } from "@/i18n/tool-setup";
import { isSafeHttpUrl, type ToolTaskSnapshot } from "@/lib/tool-registry/setup";
import {
  guidedStepsOf,
  isGuidedAwaiting,
  type GuidedResumeRequest,
  type GuidedSuiteStep,
} from "@/lib/tool-registry/setup-guided";
import { StatusPill } from "./shared";
import { describeSetupError, displayToolName } from "./tool-setup-helpers";

export type GuidedTaskActions = {
  onResume: (taskId: string, req: GuidedResumeRequest) => Promise<unknown>;
  onCancel: (taskId: string) => Promise<unknown>;
};

type GuidedTaskPanelProps = GuidedTaskActions & {
  task: ToolTaskSnapshot;
};

type GuidedStepRowProps = {
  taskId: string;
  step: GuidedSuiteStep;
  path: string;
  busy: boolean;
  onPathChange: (value: string) => void;
};

function ExternalAnchor(props: { href: string | null; testId: string; label: string }) {
  if (!isSafeHttpUrl(props.href)) return null;
  return (
    <a
      href={props.href}
      target="_blank"
      rel="noreferrer noopener"
      data-testid={props.testId}
      className="inline-flex items-center gap-1 text-brand underline"
    >
      {props.label}
      <ExternalLink className="size-3" aria-hidden />
    </a>
  );
}

function GuidedStepRow({ taskId, step, path, busy, onPathChange }: GuidedStepRowProps) {
  const t = useToolSetupT();
  const label = displayToolName(step.suite_id, t);
  const testKey = `${taskId}-${step.suite_id}`;
  return (
    <div className="space-y-1.5 rounded-lg border border-line bg-surface-2 p-2.5 text-[12px]">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        <span className="font-medium text-foreground">{label}</span>
        <span className="font-mono text-[11px] text-fg-muted">v{step.version}</span>
        <ExternalAnchor
          href={step.download_url}
          testId={`guided-download-${testKey}`}
          label={t("setup.guided.downloadPage")}
        />
        <ExternalAnchor
          href={step.license_url}
          testId={`guided-license-${testKey}`}
          label={t("setup.guided.licensePage")}
        />
      </div>
      <div className="text-fg-muted">{t("setup.guided.stepDownload")}</div>
      {step.instructions && <div className="text-fg-muted">{step.instructions}</div>}
      {step.expected_file && (
        <div className="text-fg-muted">
          {t("setup.guided.expectedFile")}
          <span className="font-mono text-foreground">{step.expected_file}</span>
        </div>
      )}
      <label className="flex flex-col gap-1">
        <span className="text-fg-muted">{t("setup.guided.pathLabel", { tool: label })}</span>
        <Input
          data-testid={`guided-path-${testKey}`}
          value={path}
          disabled={busy}
          placeholder={t("setup.guided.pathPlaceholder")}
          onChange={(e) => onPathChange(e.target.value)}
          className="h-8 bg-background font-mono text-[12px]"
        />
      </label>
    </div>
  );
}

export function GuidedTaskPanel({ task, onResume, onCancel }: GuidedTaskPanelProps) {
  const t = useToolSetupT();
  const steps = guidedStepsOf(task);
  const [paths, setPaths] = useState<Record<string, string>>({});
  const [accepted, setAccepted] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const id = task.task_id;
  const allNamed = steps.length > 0 && steps.every((s) => (paths[s.suite_id] ?? "").trim().length > 0);

  const run = async (action: () => Promise<unknown>) => {
    setBusy(true);
    setError(null);
    try {
      await action();
    } catch (err) {
      setError(describeSetupError(err, t).message);
    } finally {
      setBusy(false);
    }
  };

  const resume = () => {
    const named = Object.fromEntries(steps.map((s) => [s.suite_id, (paths[s.suite_id] ?? "").trim()]));
    void run(() => onResume(id, { paths_by_suite: named, accepted_license: accepted }));
  };

  return (
    <div data-testid={`guided-task-${id}`} className="space-y-2.5 rounded-xl border border-line bg-card p-3.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="text-[13px] font-semibold text-foreground">{t("setup.guided.title")}</div>
        <StatusPill status="awaiting_user" tone="warn" label={t("setup.task.stage.awaiting_user")} />
      </div>
      <div className="text-[12px] text-fg-muted">{t("setup.task.awaitingUser")}</div>
      {steps.map((step) => (
        <GuidedStepRow
          key={step.suite_id}
          taskId={id}
          step={step}
          path={paths[step.suite_id] ?? ""}
          busy={busy}
          onPathChange={(value) => setPaths((prev) => ({ ...prev, [step.suite_id]: value }))}
        />
      ))}
      <div className="text-[12px] text-fg-muted">{t("setup.guided.stepLink")}</div>
      <label className="flex items-start gap-2 text-[12px]">
        <input
          type="checkbox"
          className="mt-0.5"
          data-testid={`guided-accept-${id}`}
          checked={accepted}
          disabled={busy}
          onChange={(e) => setAccepted(e.target.checked)}
        />
        <span>{t("setup.guided.acceptLicense")}</span>
      </label>
      {error && (
        <div role="alert" data-testid={`guided-error-${id}`} className="text-[12px] text-destructive">
          {error}
        </div>
      )}
      <div className="flex justify-end gap-2">
        <Button
          type="button"
          variant="outline"
          size="sm"
          disabled={busy}
          data-testid={`guided-cancel-${id}`}
          onClick={() => void run(() => onCancel(id))}
        >
          {t("setup.task.cancel")}
        </Button>
        <Button
          type="button"
          size="sm"
          disabled={busy || !allNamed || !accepted}
          data-testid={`guided-resume-${id}`}
          onClick={resume}
        >
          {busy ? t("setup.guided.resuming") : t("setup.guided.resume")}
        </Button>
      </div>
    </div>
  );
}

type GuidedTasksSectionProps = GuidedTaskActions & {
  tasks: readonly ToolTaskSnapshot[];
};

/** Every guided task waiting for the user, as the API reports it. */
export function GuidedTasksSection({ tasks, onResume, onCancel }: GuidedTasksSectionProps) {
  const waiting = tasks.filter(isGuidedAwaiting);
  if (waiting.length === 0) return null;
  return (
    <div data-testid="guided-tasks" className="space-y-2">
      {waiting.map((task) => (
        <GuidedTaskPanel key={task.task_id} task={task} onResume={onResume} onCancel={onCancel} />
      ))}
    </div>
  );
}
