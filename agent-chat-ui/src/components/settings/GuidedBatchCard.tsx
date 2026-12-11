"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";

import { Button } from "@/components/ui/button";
import { useToolSetupT } from "@/i18n/tool-setup";
import type { RestrictedToolCatalogSpec, ToolTaskSnapshot } from "@/lib/tool-registry/setup";
import type { AdoptRestrictedRequest, AdoptRestrictedResponse } from "@/lib/tool-registry/setup-adopt";
import {
  isGuidedAwaiting,
  taskSuiteIds,
  type GuidedResumeRequest,
} from "@/lib/tool-registry/setup-guided";
import { cn } from "@/lib/utils";
import { GuidedTaskPanel } from "./GuidedTaskPanel";
import { StatusPill } from "./shared";
import { describeSetupError, displayToolName } from "./tool-setup-helpers";

export type GuidedBatchActions = {
  onStartGuided: (suites: string[]) => Promise<ToolTaskSnapshot>;
  onResumeGuided: (taskId: string, req: GuidedResumeRequest) => Promise<ToolTaskSnapshot>;
  onCancelTask: (taskId: string) => Promise<ToolTaskSnapshot>;
};

type GuidedBatchCardProps = GuidedBatchActions & {
  tools: readonly RestrictedToolCatalogSpec[];
  tasks: readonly ToolTaskSnapshot[];
  onAdoptRestricted?: (name: string, req: AdoptRestrictedRequest) => Promise<AdoptRestrictedResponse>;
  onBusyChange?: (busy: boolean) => void;
};

function MismatchBannerList(props: {
  tools: readonly RestrictedToolCatalogSpec[];
  busy: boolean;
  adoptingTool: string | null;
  onUseLocal?: (tool: RestrictedToolCatalogSpec) => void;
}) {
  const { tools, busy, adoptingTool, onUseLocal } = props;
  const t = useToolSetupT();
  const mismatched = tools.filter((tool) => Boolean(tool.host_mismatch_path));
  if (mismatched.length === 0) return null;

  return (
    <div className="space-y-1.5">
      {mismatched.map((tool) => (
        <div
          key={tool.name}
          className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-warning/30 bg-surface-2 px-2.5 py-2 text-[12px]"
        >
          <div className="min-w-0 flex-1">
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="font-medium text-foreground">{displayToolName(tool.name, t)}</span>
              <span data-testid={`guided-batch-mismatch-status-${tool.name}`}>
                <StatusPill status="mismatch" tone="warn" label={t("setup.discovery.unverifiedVersion")} />
              </span>
            </div>
            <div
              data-testid={`guided-batch-mismatch-path-${tool.name}`}
              className="mt-0.5 truncate font-mono text-[11px] text-fg-subtle"
              title={tool.host_mismatch_path ?? undefined}
            >
              {tool.host_mismatch_path}
            </div>
            <div data-testid={`guided-batch-mismatch-note-${tool.name}`} className="mt-0.5 text-[11px] text-fg-muted">
              {t("setup.discovery.unverifiedNote")}
            </div>
          </div>
          {onUseLocal && (
            <Button
              type="button"
              variant="outline"
              size="sm"
              className="h-7 shrink-0 text-[12px]"
              disabled={busy}
              data-testid={`wizard-use-local-${tool.name}`}
              onClick={() => onUseLocal(tool)}
            >
              {adoptingTool === tool.name
                ? t("setup.discovery.adopting")
                : t("setup.discovery.useLocalVersion")}
            </Button>
          )}
        </div>
      ))}
    </div>
  );
}

function ToolSelectorRow(props: {
  tools: readonly RestrictedToolCatalogSpec[];
  selected: ReadonlySet<string>;
  busy: boolean;
  onToggle: (name: string, checked: boolean) => void;
}) {
  const { tools, selected, busy, onToggle } = props;
  const t = useToolSetupT();
  return (
    <div className="space-y-1.5">
      <div className="text-[12px] font-medium text-fg-muted">{t("setup.guided.toolsLabel")}</div>
      <div className="flex flex-wrap gap-2">
        {tools.map((tool) => {
          const checked = selected.has(tool.name);
          return (
            <label
              key={tool.name}
              data-testid={`guided-batch-tool-${tool.name}`}
              className={cn(
                "inline-flex cursor-pointer items-center gap-1.5 rounded-md border px-2.5 py-1 text-[12px] transition-colors",
                checked ? "border-brand bg-brand/10 text-foreground" : "border-line bg-surface-2 text-fg-muted",
              )}
            >
              <input
                type="checkbox"
                checked={checked}
                disabled={busy}
                onChange={(e) => onToggle(tool.name, e.target.checked)}
              />
              <span className="font-medium">{displayToolName(tool.name, t)}</span>
              <span className="font-mono text-[11px] text-fg-muted">v{tool.version}</span>
            </label>
          );
        })}
      </div>
    </div>
  );
}

function useGuidedBatchController(props: GuidedBatchCardProps) {
  const { tools, tasks, onStartGuided, onAdoptRestricted, onBusyChange } = props;
  const t = useToolSetupT();
  const [deselected, setDeselected] = useState<Set<string>>(() => new Set());
  const [starting, setStarting] = useState(false);
  const [adoptingTool, setAdoptingTool] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const onBusyChangeRef = useRef(onBusyChange);
  onBusyChangeRef.current = onBusyChange;

  useEffect(() => () => onBusyChangeRef.current?.(false), []);

  const toolNames = useMemo(() => new Set(tools.map((tool) => tool.name)), [tools]);
  const waitingTasks = useMemo(
    () => tasks.filter((task) => isGuidedAwaiting(task) && taskSuiteIds(task).some((id) => toolNames.has(id))),
    [tasks, toolNames],
  );
  const openTools = useMemo(() => {
    const waiting = new Set(waitingTasks.flatMap(taskSuiteIds));
    return tools.filter((tool) => !waiting.has(tool.name));
  }, [tools, waitingTasks]);
  const selected = useMemo(
    () => new Set(openTools.filter((tool) => !deselected.has(tool.name)).map((tool) => tool.name)),
    [openTools, deselected],
  );
  const busy = starting || adoptingTool !== null;

  const runBusy = async (mark: () => void, action: () => Promise<unknown>, unmark: () => void) => {
    mark();
    setError(null);
    onBusyChange?.(true);
    try {
      await action();
    } catch (err) {
      setError(describeSetupError(err, t).message);
    } finally {
      unmark();
      onBusyChangeRef.current?.(false);
    }
  };

  const handleStart = () => {
    if (busy || selected.size === 0) return;
    void runBusy(() => setStarting(true), () => onStartGuided([...selected]), () => setStarting(false));
  };

  const handleUseLocal = (tool: RestrictedToolCatalogSpec) => {
    const path = tool.host_mismatch_path;
    if (!onAdoptRestricted || !path || busy) return;
    void runBusy(
      () => setAdoptingTool(tool.name),
      () => onAdoptRestricted(tool.name, { path, allow_unverified_version: true }),
      () => setAdoptingTool(null),
    );
  };

  const toggleTool = (name: string, checked: boolean) =>
    setDeselected((prev) => {
      const next = new Set(prev);
      if (checked) next.delete(name);
      else next.add(name);
      return next;
    });

  return { waitingTasks, openTools, selected, busy, starting, adoptingTool, error, toggleTool, handleStart, handleUseLocal };
}

/** Case ③: tools the user downloads personally; one guided task waits for them, then links the programs. */
export function GuidedBatchCard(props: GuidedBatchCardProps) {
  const t = useToolSetupT();
  const ctrl = useGuidedBatchController(props);
  if (props.tools.length === 0) return null;

  return (
    <div data-testid="guided-batch-card" className="space-y-3 rounded-xl border border-line bg-card p-3.5">
      <div className="space-y-0.5">
        <div className="text-[13px] font-semibold text-foreground">{t("setup.guided.title")}</div>
        <div className="text-[12px] text-fg-muted">{t("setup.guided.desc")}</div>
      </div>

      <MismatchBannerList
        tools={props.tools}
        busy={ctrl.busy}
        adoptingTool={ctrl.adoptingTool}
        onUseLocal={props.onAdoptRestricted ? ctrl.handleUseLocal : undefined}
      />

      {ctrl.waitingTasks.map((task) => (
        <GuidedTaskPanel
          key={task.task_id}
          task={task}
          onResume={props.onResumeGuided}
          onCancel={props.onCancelTask}
        />
      ))}

      {ctrl.openTools.length > 0 && (
        <>
          <ToolSelectorRow tools={ctrl.openTools} selected={ctrl.selected} busy={ctrl.busy} onToggle={ctrl.toggleTool} />
          <div className="flex justify-end">
            <Button
              type="button"
              size="sm"
              disabled={ctrl.busy || ctrl.selected.size === 0}
              data-testid="guided-start"
              onClick={ctrl.handleStart}
            >
              {ctrl.starting ? t("setup.guided.starting") : t("setup.guided.start")}
            </Button>
          </div>
        </>
      )}

      {ctrl.error && (
        <div role="alert" data-testid="guided-batch-error" className="text-[12px] text-destructive">
          {ctrl.error}
        </div>
      )}
    </div>
  );
}
