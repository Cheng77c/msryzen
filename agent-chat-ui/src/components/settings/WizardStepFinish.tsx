"use client";

import React, { useState } from "react";
import { CheckCircle2 } from "lucide-react";

import { Button } from "@/components/ui/button";
import { useToolSetupT } from "@/i18n/tool-setup";
import {
  formatBytes,
  isTaskActive,
  type AcademicProfile,
  type CatalogModuleSpec,
  type RequestCodeResponse,
  type ResolvedVendorLicense,
  type RestrictedAcquireRequest,
  type RestrictedToolCatalogSpec,
  type ToolTaskSnapshot,
} from "@/lib/tool-registry/setup";
import type {
  AdoptRestrictedRequest,
  AdoptRestrictedResponse,
  BatchNesvilabCodesRequest,
  BatchNesvilabCodesResponse,
} from "@/lib/tool-registry/setup-adopt";
import { NesvilabBatchCard } from "./NesvilabBatchCard";
import { StatusPill } from "./shared";
import { VendorLicenseChecklist } from "./VendorLicenseChecklist";
import { STAGE_LABEL_KEY, STRATEGY_ACTION_KEY, describeSetupError, displayToolName } from "./tool-setup-helpers";

function Step3TasksCard({ tasks }: { tasks: readonly ToolTaskSnapshot[] }) {
  const t = useToolSetupT();
  const visibleTasks = tasks.filter((task) => isTaskActive(task) || task.status === "failed");
  if (visibleTasks.length === 0) return null;
  return (
    <div data-testid="wizard-step3-tasks" className="space-y-1.5 rounded-lg border border-line bg-surface-2 p-3 text-[12px]">
      <div className="font-medium text-foreground">{t("setup.wizard.step4.tasksHeading")}</div>
      {visibleTasks.map((task) => (
        <div key={task.task_id} className="flex flex-wrap items-center justify-between gap-2 text-fg-muted">
          <span>{task.targets.map((n) => displayToolName(n, t)).join(", ")}</span>
          <span>{t(STAGE_LABEL_KEY[task.stage] ?? "setup.task.stage.queued")}</span>
        </div>
      ))}
    </div>
  );
}

function MissingModulesCard(props: {
  pendingModules: readonly CatalogModuleSpec[];
  vendorLicenses: readonly ResolvedVendorLicense[];
  acceptedVendors: ReadonlySet<string>;
  installing: boolean;
  submitted: boolean;
  onToggleVendor: (id: string, checked: boolean) => void;
  onStartInstall: () => void;
}) {
  const { pendingModules, vendorLicenses, acceptedVendors, installing, submitted, onToggleVendor, onStartInstall } = props;
  const t = useToolSetupT();
  const allVendorsAccepted = vendorLicenses.every((v) => acceptedVendors.has(v.id));
  const canStartInstall = allVendorsAccepted && !installing && !submitted;

  return (
    <div className="space-y-2.5 rounded-xl border border-line bg-card p-3.5">
      <div className="text-[13px] font-semibold text-foreground">
        {t("setup.wizard.step3.openModulesHeading")}
      </div>
      <div className="flex flex-wrap gap-1.5">
        {pendingModules.map((mod) => (
          <span
            key={mod.name}
            className="rounded-md border border-line bg-surface-2 px-2 py-0.5 text-[12px] text-foreground"
          >
            {displayToolName(mod.name, t)} ({formatBytes(mod.size_bytes)})
          </span>
        ))}
      </div>
      <VendorLicenseChecklist
        licenses={vendorLicenses}
        accepted={acceptedVendors}
        disabled={installing || submitted}
        testIdPrefix="wizard-vendor-license"
        heading={t("setup.wizard.step4.vendorHeading")}
        onToggle={onToggleVendor}
      />
      <div className="flex justify-end">
        <Button
          type="button"
          size="sm"
          disabled={!canStartInstall}
          data-testid="wizard-start-install"
          onClick={onStartInstall}
        >
          {installing ? t("setup.wizard.step4.starting") : t("setup.wizard.step3.startInstall")}
        </Button>
      </div>
    </div>
  );
}

function MissingOtherRestrictedList(props: {
  tools: readonly RestrictedToolCatalogSpec[];
  managedAvailable: boolean;
  adoptingTool: string | null;
  onUseLocal?: (tool: RestrictedToolCatalogSpec) => void;
  onOpenRestricted: (spec: RestrictedToolCatalogSpec) => void;
}) {
  const { tools, managedAvailable, adoptingTool, onUseLocal, onOpenRestricted } = props;
  const t = useToolSetupT();
  if (tools.length === 0) return null;

  return (
    <ul className="space-y-2">
      {tools.map((tool) => {
        const label = displayToolName(tool.name, t);
        const hasMismatch = Boolean(tool.host_mismatch_path);
        return (
          <li
            key={tool.name}
            data-testid={`wizard-missing-restricted-${tool.name}`}
            className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-line bg-card px-3 py-2 text-[13px]"
          >
            <div className="min-w-0 flex-1">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-medium text-foreground">{label}</span>
                <span className="font-mono text-[11px] text-fg-muted">v{tool.version}</span>
                {hasMismatch && (
                  <StatusPill status="mismatch" tone="warn" label={t("setup.discovery.unverifiedVersion")} />
                )}
              </div>
              {hasMismatch && (
                <div className="mt-0.5 text-[11px] text-fg-muted">{t("setup.discovery.unverifiedNote")}</div>
              )}
            </div>
            <div className="flex flex-wrap gap-1.5">
              {hasMismatch && onUseLocal && (
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  disabled={adoptingTool !== null}
                  data-testid={`wizard-use-local-${tool.name}`}
                  onClick={() => onUseLocal(tool)}
                >
                  {adoptingTool === tool.name
                    ? t("setup.discovery.adopting")
                    : t("setup.discovery.useLocalVersion")}
                </Button>
              )}
              {managedAvailable && (
                <Button
                  type="button"
                  variant={hasMismatch ? "default" : "outline"}
                  size="sm"
                  disabled={adoptingTool !== null}
                  data-testid={hasMismatch ? `wizard-acquire-verified-${tool.name}` : `wizard-acquire-${tool.name}`}
                  onClick={() => onOpenRestricted(tool)}
                >
                  {hasMismatch
                    ? t("setup.discovery.getVerifiedVersionNum", { version: tool.version })
                    : t(STRATEGY_ACTION_KEY[tool.acquire])}
                </Button>
              )}
            </div>
          </li>
        );
      })}
    </ul>
  );
}

export type WizardStepFinishProps = {
  managedAvailable: boolean;
  modules: readonly CatalogModuleSpec[];
  academicProfile: AcademicProfile | null;
  pendingModules: readonly CatalogModuleSpec[];
  vendorLicenses: readonly ResolvedVendorLicense[];
  acceptedVendors: ReadonlySet<string>;
  missingRestrictedTools: readonly RestrictedToolCatalogSpec[];
  hostReusedTools: readonly RestrictedToolCatalogSpec[];
  tasks: readonly ToolTaskSnapshot[];
  installing: boolean;
  submitted: boolean;
  completing: boolean;
  batchBusy: boolean;
  error: string | null;
  onToggleVendor: (id: string, checked: boolean) => void;
  onOpenRestricted: (spec: RestrictedToolCatalogSpec) => void;
  onAdoptRestricted?: (name: string, req: AdoptRestrictedRequest) => Promise<AdoptRestrictedResponse>;
  onRequestNesvilabBatchCodes: (req: BatchNesvilabCodesRequest) => Promise<BatchNesvilabCodesResponse>;
  onAcquireRestricted: (
    name: string,
    req: RestrictedAcquireRequest,
  ) => Promise<ToolTaskSnapshot | RequestCodeResponse>;
  waitForTask?: (taskId: string, signal?: AbortSignal) => Promise<ToolTaskSnapshot>;
  onBatchBusyChange: (busy: boolean) => void;
  onStartInstall: () => void;
  onEnterWorkbench: () => void;
  onBack: () => void;
};

function MissingRestrictedSection(props: {
  missingNesvilab: readonly RestrictedToolCatalogSpec[];
  missingOther: readonly RestrictedToolCatalogSpec[];
  managedAvailable: boolean;
  modules: readonly CatalogModuleSpec[];
  academicProfile: AcademicProfile | null;
  adoptingTool: string | null;
  onRequestNesvilabBatchCodes: (req: BatchNesvilabCodesRequest) => Promise<BatchNesvilabCodesResponse>;
  onAcquireRestricted: (
    name: string,
    req: RestrictedAcquireRequest,
  ) => Promise<ToolTaskSnapshot | RequestCodeResponse>;
  onAdoptRestricted?: (name: string, req: AdoptRestrictedRequest) => Promise<AdoptRestrictedResponse>;
  waitForTask?: (taskId: string, signal?: AbortSignal) => Promise<ToolTaskSnapshot>;
  onBatchBusyChange: (busy: boolean) => void;
  onUseLocal?: (tool: RestrictedToolCatalogSpec) => void;
  onOpenRestricted: (spec: RestrictedToolCatalogSpec) => void;
}) {
  const {
    missingNesvilab, missingOther, managedAvailable, modules, academicProfile, adoptingTool,
    onRequestNesvilabBatchCodes, onAcquireRestricted, onAdoptRestricted, waitForTask,
    onBatchBusyChange, onUseLocal, onOpenRestricted,
  } = props;
  const t = useToolSetupT();
  if (missingNesvilab.length === 0 && missingOther.length === 0) return null;

  return (
    <div className="space-y-3">
      <div className="text-[13px] font-semibold text-foreground">
        {t("setup.wizard.step3.missingRestrictedHeading")}
      </div>
      {missingNesvilab.length > 0 && (
        <NesvilabBatchCard
          tools={missingNesvilab}
          modules={modules}
          academicProfile={academicProfile}
          onRequestBatchCodes={onRequestNesvilabBatchCodes}
          onAcquireRestricted={onAcquireRestricted}
          onAdoptRestricted={onAdoptRestricted}
          waitForTask={waitForTask}
          onBusyChange={onBatchBusyChange}
        />
      )}
      <MissingOtherRestrictedList
        tools={missingOther}
        managedAvailable={managedAvailable}
        adoptingTool={adoptingTool}
        onUseLocal={onUseLocal}
        onOpenRestricted={onOpenRestricted}
      />
    </div>
  );
}

function splitMissingRestricted(
  tools: readonly RestrictedToolCatalogSpec[],
  managedAvailable: boolean,
): { nesvilab: RestrictedToolCatalogSpec[]; other: RestrictedToolCatalogSpec[] } {
  if (!managedAvailable) {
    return { nesvilab: [], other: tools.filter((r) => Boolean(r.host_mismatch_path)) };
  }
  return {
    nesvilab: tools.filter((r) => r.acquire === "nesvilab_upgrader"),
    other: tools.filter((r) => r.acquire !== "nesvilab_upgrader"),
  };
}

function Step3Footer(props: {
  visibleError: string | null;
  submitted: boolean;
  navDisabled: boolean;
  enterDisabled: boolean;
  primaryEnter: boolean;
  onBack: () => void;
  onEnterWorkbench: () => void;
}) {
  const { visibleError, submitted, navDisabled, enterDisabled, primaryEnter, onBack, onEnterWorkbench } = props;
  const t = useToolSetupT();
  return (
    <>
      {visibleError && (
        <div role="alert" data-testid="wizard-install-error" className="text-[13px] text-destructive">
          {visibleError}
        </div>
      )}
      {submitted && (
        <div role="status" data-testid="wizard-install-submitted" className="text-[13px] text-success">
          {t("setup.wizard.step4.submitted")}
        </div>
      )}
      <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
        <Button type="button" variant="outline" size="sm" disabled={navDisabled} onClick={onBack}>
          {t("setup.wizard.back")}
        </Button>
        <Button
          type="button"
          variant={primaryEnter ? "default" : "outline"}
          size="sm"
          disabled={enterDisabled}
          data-testid="wizard-enter-workbench"
          onClick={onEnterWorkbench}
        >
          {primaryEnter ? t("setup.wizard.step3.enterWorkbench") : t("setup.wizard.step3.laterEnterWorkbench")}
        </Button>
      </div>
    </>
  );
}

export function WizardStepFinish(props: WizardStepFinishProps) {
  const {
    managedAvailable, modules, academicProfile, pendingModules, vendorLicenses,
    acceptedVendors, missingRestrictedTools, hostReusedTools, tasks,
    installing, submitted, completing, batchBusy, error,
    onToggleVendor, onOpenRestricted, onAdoptRestricted, onRequestNesvilabBatchCodes,
    onAcquireRestricted, waitForTask, onBatchBusyChange, onStartInstall, onEnterWorkbench, onBack,
  } = props;
  const t = useToolSetupT();
  const [adoptingTool, setAdoptingTool] = useState<string | null>(null);
  const [adoptError, setAdoptError] = useState<string | null>(null);

  const hasModules = managedAvailable && pendingModules.length > 0;
  const { nesvilab: missingNesvilab, other: missingOther } = splitMissingRestricted(
    missingRestrictedTools,
    managedAvailable,
  );
  const allReady = !hasModules && missingRestrictedTools.length === 0;

  const handleUseLocal = async (tool: RestrictedToolCatalogSpec) => {
    if (!onAdoptRestricted || !tool.host_mismatch_path || adoptingTool !== null) return;
    setAdoptingTool(tool.name);
    setAdoptError(null);
    try {
      await onAdoptRestricted(tool.name, { path: tool.host_mismatch_path, allow_unverified_version: true });
    } catch (err) {
      setAdoptError(describeSetupError(err, t).message);
    } finally {
      setAdoptingTool(null);
    }
  };

  return (
    <div className="space-y-4" data-testid="wizard-step-3">
      <div className="space-y-1">
        <h3 className="text-[15px] font-semibold text-foreground">{t("setup.wizard.step3.title")}</h3>
        <p className="text-[13px] text-fg-muted">{t("setup.wizard.step3.desc")}</p>
      </div>

      {hostReusedTools.length > 0 && (
        <div
          data-testid="wizard-auto-reused-note"
          className="rounded-lg border border-line bg-surface-2 px-3 py-1.5 text-[12px] text-fg-muted"
        >
          {t("setup.wizard.step3.autoReusedNote", {
            tools: hostReusedTools.map((r) => displayToolName(r.name, t)).join(", "),
          })}
        </div>
      )}

      {allReady && (
        <div
          data-testid="wizard-all-ready"
          className="flex items-center gap-2.5 rounded-xl border border-success/30 bg-success/10 px-4 py-3 text-[13px] text-success"
        >
          <CheckCircle2 className="size-4 shrink-0" aria-hidden />
          <span>{t("setup.wizard.step3.allReadyBanner")}</span>
        </div>
      )}

      {hasModules && (
        <MissingModulesCard
          pendingModules={pendingModules}
          vendorLicenses={vendorLicenses}
          acceptedVendors={acceptedVendors}
          installing={installing}
          submitted={submitted}
          onToggleVendor={onToggleVendor}
          onStartInstall={onStartInstall}
        />
      )}

      <MissingRestrictedSection
        missingNesvilab={missingNesvilab}
        missingOther={missingOther}
        managedAvailable={managedAvailable}
        modules={modules}
        academicProfile={academicProfile}
        adoptingTool={adoptingTool}
        onRequestNesvilabBatchCodes={onRequestNesvilabBatchCodes}
        onAcquireRestricted={onAcquireRestricted}
        onAdoptRestricted={onAdoptRestricted}
        waitForTask={waitForTask}
        onBatchBusyChange={onBatchBusyChange}
        onUseLocal={onAdoptRestricted ? (tool) => void handleUseLocal(tool) : undefined}
        onOpenRestricted={onOpenRestricted}
      />

      <Step3TasksCard tasks={tasks} />

      <Step3Footer
        visibleError={error ?? adoptError}
        submitted={submitted}
        navDisabled={installing || completing || batchBusy}
        enterDisabled={completing || batchBusy}
        primaryEnter={allReady || submitted}
        onBack={onBack}
        onEnterWorkbench={onEnterWorkbench}
      />
    </div>
  );
}
