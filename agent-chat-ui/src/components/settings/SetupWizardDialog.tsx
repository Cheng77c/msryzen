"use client";

import React, { useEffect, useMemo, useState } from "react";

import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { useToolSetupT } from "@/i18n/tool-setup";
import type {
  AcademicProfile,
  AddScanDirResponse,
  ModuleInstallRequest,
  RefreshDiscoveryResponse,
  RequestCodeResponse,
  RestrictedAcquireRequest,
  RestrictedToolCatalogSpec,
  ScanDirRequest,
  ScanDirResponse,
  ScanDirsResponse,
  ToolTaskSnapshot,
  ToolsCatalog,
} from "@/lib/tool-registry/setup";
import {
  requestNesvilabBatchCodes,
  type AdoptDetectedResponse,
  type AdoptRestrictedRequest,
  type AdoptRestrictedResponse,
  type BatchNesvilabCodesRequest,
  type BatchNesvilabCodesResponse,
} from "@/lib/tool-registry/setup-adopt";
import { RestrictedAcquireDialog } from "./RestrictedAcquireDialog";
import { WizardStepModel, WizardStepScenarios } from "./SetupWizardSteps";
import { WizardStepFinish } from "./WizardStepFinish";
import { describeSetupError } from "./tool-setup-helpers";
import {
  computeWizardPlan,
  defaultScenarioSelection,
  toggleModuleExclusion,
  type WizardPlan,
} from "./wizard-plan";

type WizardStep = 1 | 2 | 3;

type SetupWizardDialogProps = {
  open: boolean;
  catalog: ToolsCatalog;
  academicProfile: AcademicProfile | null;
  modelUsable: boolean;
  tasks: readonly ToolTaskSnapshot[];
  pickerContainer?: Element | null;
  onOpenModelSettings: () => void;
  onInstallModules: (req: ModuleInstallRequest) => Promise<ToolTaskSnapshot>;
  onAcquireRestricted: (
    name: string,
    req: RestrictedAcquireRequest,
  ) => Promise<ToolTaskSnapshot | RequestCodeResponse>;
  onAdoptRestricted?: (name: string, req: AdoptRestrictedRequest) => Promise<AdoptRestrictedResponse>;
  onAdoptDetectedRestricted?: (tools?: string[]) => Promise<AdoptDetectedResponse>;
  onRequestNesvilabBatchCodes?: (req: BatchNesvilabCodesRequest) => Promise<BatchNesvilabCodesResponse>;
  onScanDirectory: (req: ScanDirRequest) => Promise<ScanDirResponse>;
  onAddCustomScanDir?: (path: string) => Promise<AddScanDirResponse>;
  onRemoveCustomScanDir?: (path: string) => Promise<ScanDirsResponse>;
  onRefreshDiscovery?: () => Promise<RefreshDiscoveryResponse>;
  waitForTask?: (taskId: string, signal?: AbortSignal) => Promise<ToolTaskSnapshot>;
  onCompleteWizard: () => Promise<void>;
  onClose: () => void;
};

const toggleSetValue = (prev: ReadonlySet<string>, value: string, force?: boolean): Set<string> => {
  const next = new Set(prev);
  const add = force === undefined ? !next.has(value) : force;
  if (add) next.add(value);
  else next.delete(value);
  return next;
};

const clearScenarioExclusions = (
  prev: ReadonlySet<string>,
  catalog: ToolsCatalog,
  scenarioId: string,
): Set<string> => {
  const sc = catalog.scenarios.find((s) => s.id === scenarioId);
  const mods = sc?.missing_modules ?? sc?.modules ?? [];
  if (mods.length === 0) return new Set(prev);
  const next = new Set(prev);
  for (const m of mods) next.delete(m);
  return next;
};

function WizardActiveStep(props: {
  step: WizardStep;
  catalog: ToolsCatalog;
  academicProfile: AcademicProfile | null;
  modelUsable: boolean;
  tasks: readonly ToolTaskSnapshot[];
  portalTarget?: Element | null;
  selectedScenarios: ReadonlySet<string>;
  restrictedByName: ReadonlyMap<string, RestrictedToolCatalogSpec>;
  plan: WizardPlan;
  acceptedVendors: ReadonlySet<string>;
  installing: boolean;
  submitted: boolean;
  completing: boolean;
  batchBusy: boolean;
  installError: string | null;
  onOpenModelSettings: () => void;
  onAcquireRestricted: SetupWizardDialogProps["onAcquireRestricted"];
  onAdoptRestricted?: SetupWizardDialogProps["onAdoptRestricted"];
  onRequestNesvilabBatchCodes: NonNullable<SetupWizardDialogProps["onRequestNesvilabBatchCodes"]>;
  onScanDirectory: SetupWizardDialogProps["onScanDirectory"];
  onAddCustomScanDir?: SetupWizardDialogProps["onAddCustomScanDir"];
  onRemoveCustomScanDir?: SetupWizardDialogProps["onRemoveCustomScanDir"];
  onRefreshDiscovery?: SetupWizardDialogProps["onRefreshDiscovery"];
  waitForTask?: SetupWizardDialogProps["waitForTask"];
  onToggleScenario: (id: string) => void;
  onToggleModule: (modName: string, checked: boolean) => void;
  onToggleVendor: (id: string, checked: boolean) => void;
  onOpenRestricted: (spec: RestrictedToolCatalogSpec) => void;
  onBatchBusyChange: (busy: boolean) => void;
  onStartInstall: () => void;
  onEnterWorkbench: () => void;
  onGoStep: (delta: 1 | -1) => void;
}) {
  const {
    step, catalog, academicProfile, modelUsable, tasks, portalTarget, selectedScenarios,
    restrictedByName, plan, acceptedVendors, installing, submitted, completing, batchBusy,
    installError, onOpenModelSettings, onAcquireRestricted, onAdoptRestricted,
    onRequestNesvilabBatchCodes, onScanDirectory, onAddCustomScanDir, onRemoveCustomScanDir,
    onRefreshDiscovery, waitForTask, onToggleScenario, onToggleModule, onToggleVendor,
    onOpenRestricted, onBatchBusyChange, onStartInstall, onEnterWorkbench, onGoStep,
  } = props;
  if (step === 1) {
    return (
      <WizardStepModel
        modelUsable={modelUsable}
        onOpenModelSettings={onOpenModelSettings}
        onNext={() => onGoStep(1)}
        onSkip={() => onGoStep(1)}
      />
    );
  }
  if (step === 2) {
    return (
      <WizardStepScenarios
        catalog={catalog}
        portalTarget={portalTarget}
        selectedScenarios={selectedScenarios}
        restrictedByName={restrictedByName}
        candidatePendingModules={plan.candidatePendingModules}
        pendingModules={plan.pendingModules}
        missingRestrictedCount={plan.missingRestrictedTools.length}
        requiredByMap={plan.requiredByMap}
        estimatedDownloadBytes={plan.estimatedBytes}
        onScanDirectory={onScanDirectory}
        onAddCustomScanDir={onAddCustomScanDir}
        onRemoveCustomScanDir={onRemoveCustomScanDir}
        onRefreshDiscovery={onRefreshDiscovery}
        onAdoptRestricted={onAdoptRestricted}
        onOpenRestricted={onOpenRestricted}
        onToggleScenario={onToggleScenario}
        onToggleModule={onToggleModule}
        onBack={() => onGoStep(-1)}
        onNext={() => onGoStep(1)}
      />
    );
  }
  return (
    <WizardStepFinish
      managedAvailable={catalog.managed_install_available}
      modules={catalog.modules}
      academicProfile={academicProfile}
      pendingModules={plan.pendingModules}
      vendorLicenses={plan.vendorLicenses}
      acceptedVendors={acceptedVendors}
      missingRestrictedTools={plan.missingRestrictedTools}
      hostReusedTools={plan.hostReusedTools}
      tasks={tasks}
      installing={installing}
      submitted={submitted}
      completing={completing}
      batchBusy={batchBusy}
      error={installError}
      onToggleVendor={onToggleVendor}
      onOpenRestricted={onOpenRestricted}
      onAdoptRestricted={onAdoptRestricted}
      onRequestNesvilabBatchCodes={onRequestNesvilabBatchCodes}
      onAcquireRestricted={onAcquireRestricted}
      waitForTask={waitForTask}
      onBatchBusyChange={onBatchBusyChange}
      onStartInstall={onStartInstall}
      onEnterWorkbench={onEnterWorkbench}
      onBack={() => onGoStep(-1)}
    />
  );
}

export function SetupWizardDialog(props: SetupWizardDialogProps) {
  const {
    open, catalog, academicProfile, modelUsable, tasks, pickerContainer,
    onOpenModelSettings, onInstallModules, onAcquireRestricted, onAdoptRestricted,
    onAdoptDetectedRestricted, onRequestNesvilabBatchCodes = requestNesvilabBatchCodes,
    onScanDirectory, onAddCustomScanDir, onRemoveCustomScanDir, onRefreshDiscovery,
    waitForTask, onCompleteWizard, onClose,
  } = props;
  const t = useToolSetupT();
  const [step, setStep] = useState<WizardStep>(1);
  const [contentEl, setContentEl] = useState<HTMLDivElement | null>(null);
  const [selectedScenarios, setSelectedScenarios] = useState<Set<string>>(() => defaultScenarioSelection(catalog));
  const [excludedModules, setExcludedModules] = useState<Set<string>>(() => new Set());
  const [acceptedVendors, setAcceptedVendors] = useState<Set<string>>(() => new Set());
  const [activeRestricted, setActiveRestricted] = useState<RestrictedToolCatalogSpec | null>(null);
  const [installing, setInstalling] = useState(false);
  const [submitted, setSubmitted] = useState(false);
  const [completing, setCompleting] = useState(false);
  const [batchBusy, setBatchBusy] = useState(false);
  const [installError, setInstallError] = useState<string | null>(null);

  const restrictedByName = useMemo(() => new Map(catalog.restricted.map((r) => [r.name, r])), [catalog.restricted]);
  const plan = useMemo(
    () => computeWizardPlan(catalog, selectedScenarios, excludedModules),
    [catalog, selectedScenarios, excludedModules],
  );
  const hasMissingNesvilab =
    catalog.managed_install_available &&
    plan.missingRestrictedTools.some((r) => r.acquire === "nesvilab_upgrader");

  useEffect(() => {
    if (step !== 3 || !hasMissingNesvilab) setBatchBusy(false);
  }, [step, hasMissingNesvilab]);

  const goStep = (delta: 1 | -1) => setStep(Math.max(1, Math.min(3, step + delta)) as WizardStep);

  const toggleScenario = (id: string) => {
    const wasSelected = selectedScenarios.has(id);
    setSelectedScenarios((prev) => toggleSetValue(prev, id));
    if (!wasSelected) setExcludedModules((prev) => clearScenarioExclusions(prev, catalog, id));
    setSubmitted(false);
    setInstallError(null);
  };

  const handleToggleModule = (modName: string, checked: boolean) => {
    setExcludedModules((prev) =>
      toggleModuleExclusion({ prevExcluded: prev, modName, checked, modules: catalog.modules, requiredByMap: plan.requiredByMap }),
    );
    setSubmitted(false);
    setInstallError(null);
  };

  const handleStartInstall = async () => {
    if (installing || plan.pendingModules.length === 0) return;
    setInstalling(true);
    setInstallError(null);
    try {
      const requiredVendorIds = new Set(plan.vendorLicenses.map((v) => v.id));
      await onInstallModules({
        modules: plan.pendingModules.map((m) => m.name),
        accepted_vendor_licenses: [...acceptedVendors].filter((id) => requiredVendorIds.has(id)),
      });
      setSubmitted(true);
    } catch (err) {
      setInstallError(describeSetupError(err, t).message);
    } finally {
      setInstalling(false);
    }
  };

  const handleEnterWorkbench = async () => {
    if (completing || batchBusy) return;
    setCompleting(true);
    setInstallError(null);
    try {
      if (plan.unadoptedHostMatched.length > 0 && onAdoptDetectedRestricted) {
        try {
          await onAdoptDetectedRestricted();
        } catch {
          // Fail-open so a transient host auto-adopt error never blocks entering the workbench.
        }
      }
      await onCompleteWizard();
      onClose();
    } catch (err) {
      setInstallError(describeSetupError(err, t).message);
    } finally {
      setCompleting(false);
    }
  };

  const portalTarget = contentEl ?? pickerContainer;

  return (
    <>
      <Dialog open={open} onOpenChange={(next) => { if (!next && !completing && !batchBusy) onClose(); }}>
        <DialogContent
          ref={setContentEl}
          className="max-h-[88dvh] w-[min(46rem,95vw)] gap-4 overflow-y-auto p-6"
          data-testid="setup-wizard-dialog"
        >
          <div className="space-y-1">
            <div className="flex items-center justify-between gap-2">
              <DialogTitle className="text-[18px] font-semibold text-foreground">{t("setup.wizard.title")}</DialogTitle>
              <span data-testid="wizard-step-indicator" className="text-[12px] text-fg-muted tabular-nums">
                {t("setup.wizard.stepOf", { current: step, total: 3 })}
              </span>
            </div>
            <DialogDescription className="text-[13px] text-fg-muted">{t("setup.wizard.subtitle")}</DialogDescription>
          </div>

          <WizardActiveStep
            step={step} catalog={catalog} academicProfile={academicProfile} modelUsable={modelUsable}
            tasks={tasks} portalTarget={portalTarget} selectedScenarios={selectedScenarios}
            restrictedByName={restrictedByName} plan={plan} acceptedVendors={acceptedVendors}
            installing={installing} submitted={submitted} completing={completing} batchBusy={batchBusy}
            installError={installError} onOpenModelSettings={onOpenModelSettings}
            onAcquireRestricted={onAcquireRestricted} onAdoptRestricted={onAdoptRestricted}
            onRequestNesvilabBatchCodes={onRequestNesvilabBatchCodes} onScanDirectory={onScanDirectory}
            onAddCustomScanDir={onAddCustomScanDir} onRemoveCustomScanDir={onRemoveCustomScanDir}
            onRefreshDiscovery={onRefreshDiscovery} waitForTask={waitForTask}
            onToggleScenario={toggleScenario} onToggleModule={handleToggleModule}
            onToggleVendor={(id, checked) => setAcceptedVendors((prev) => toggleSetValue(prev, id, checked))}
            onOpenRestricted={setActiveRestricted} onBatchBusyChange={setBatchBusy}
            onStartInstall={() => void handleStartInstall()}
            onEnterWorkbench={() => void handleEnterWorkbench()} onGoStep={goStep}
          />
        </DialogContent>
      </Dialog>

      {activeRestricted && (
        <RestrictedAcquireDialog
          tool={activeRestricted}
          modules={catalog.modules}
          academicProfile={academicProfile}
          pickerContainer={portalTarget}
          onClose={() => setActiveRestricted(null)}
          onAcquire={onAcquireRestricted}
        />
      )}
    </>
  );
}
