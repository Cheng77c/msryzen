"use client";

import React, { useState } from "react";
import { AlertCircle, CheckCircle2, ChevronDown, ChevronRight } from "lucide-react";

import { Button } from "@/components/ui/button";
import { useToolSetupT } from "@/i18n/tool-setup";
import {
  formatBytes,
  isModuleReady,
  type AddScanDirResponse,
  type CatalogModuleSpec,
  type RefreshDiscoveryResponse,
  type RestrictedToolCatalogSpec,
  type ScanDirRequest,
  type ScanDirResponse,
  type ScanDirsResponse,
  type SetupScenarioSpec,
  type ToolsCatalog,
} from "@/lib/tool-registry/setup";
import type { AdoptRestrictedRequest, AdoptRestrictedResponse } from "@/lib/tool-registry/setup-adopt";
import { useToolRegistrySnapshot } from "@/lib/tool-registry/useToolRegistry";
import { cn } from "@/lib/utils";
import { StatusPill } from "./shared";
import { WizardHostSummaryBar } from "./WizardHostSummaryBar";
import { displayToolName, resolveScenarioText } from "./tool-setup-helpers";
import { isRestrictedUsable } from "./wizard-plan";

type Step1ModelProps = {
  modelUsable: boolean;
  onOpenModelSettings: () => void;
  onNext: () => void;
  onSkip: () => void;
};

export function WizardStepModel({
  modelUsable,
  onOpenModelSettings,
  onNext,
  onSkip,
}: Step1ModelProps) {
  const t = useToolSetupT();
  return (
    <div className="space-y-4" data-testid="wizard-step-1">
      <div className="space-y-1">
        <h3 className="text-[15px] font-semibold text-foreground">{t("setup.wizard.step1.title")}</h3>
        <p className="text-[13px] text-fg-muted">{t("setup.wizard.step1.desc")}</p>
      </div>
      <div
        className={cn(
          "flex items-center gap-3 rounded-xl border p-4 text-[13px]",
          modelUsable ? "border-success/30 bg-success/10 text-success" : "border-warning/30 bg-warning/10 text-warning",
        )}
      >
        {modelUsable ? (
          <CheckCircle2 className="size-5 shrink-0" aria-hidden />
        ) : (
          <AlertCircle className="size-5 shrink-0" aria-hidden />
        )}
        <span>{modelUsable ? t("setup.wizard.step1.ready") : t("setup.wizard.step1.notReady")}</span>
      </div>
      <div className="flex flex-wrap items-center justify-between gap-2 pt-2">
        <Button type="button" variant="outline" size="sm" onClick={onOpenModelSettings}>
          {t("setup.wizard.step1.openConfig")}
        </Button>
        <div className="flex gap-2">
          {!modelUsable && (
            <Button type="button" variant="outline" size="sm" data-testid="wizard-step1-skip" onClick={onSkip}>
              {t("setup.wizard.step1.skip")}
            </Button>
          )}
          <Button type="button" size="sm" data-testid="wizard-step1-next" onClick={onNext}>
            {t("setup.wizard.next")}
          </Button>
        </div>
      </div>
    </div>
  );
}

function scenarioBadgeState(
  scenario: SetupScenarioSpec,
  moduleByName: ReadonlyMap<string, CatalogModuleSpec>,
  restrictedByName: ReadonlyMap<string, RestrictedToolCatalogSpec>,
  t: ReturnType<typeof useToolSetupT>,
): { ready: boolean; label: string } {
  const modNames = Array.isArray(scenario.missing_modules) ? scenario.missing_modules : scenario.modules;
  const missingMods = modNames.filter((m) => {
    const spec = moduleByName.get(m);
    return spec ? !isModuleReady(spec) : true;
  }).length;
  const missingRestricted = scenario.restricted.filter((rName) => {
    const spec = restrictedByName.get(rName);
    return spec ? !isRestrictedUsable(spec) : true;
  }).length;

  if (missingMods === 0 && missingRestricted === 0 && scenario.estimated_bytes === 0) {
    return { ready: true, label: t("setup.wizard.step2.allReadyBadge") };
  }
  if (scenario.estimated_bytes > 0 && missingRestricted > 0) {
    return {
      ready: false,
      label: t("setup.wizard.step2.needDownloadAndTools", {
        size: formatBytes(scenario.estimated_bytes),
        count: missingRestricted,
      }),
    };
  }
  if (scenario.estimated_bytes > 0) {
    return {
      ready: false,
      label: t("setup.wizard.step2.needDownload", { size: formatBytes(scenario.estimated_bytes) }),
    };
  }
  return {
    ready: false,
    label: t("setup.wizard.step2.needCount", { count: missingMods + missingRestricted }),
  };
}

function ScenarioCard(props: {
  scenario: SetupScenarioSpec;
  checked: boolean;
  moduleByName: ReadonlyMap<string, CatalogModuleSpec>;
  restrictedByName: ReadonlyMap<string, RestrictedToolCatalogSpec>;
  suiteLabels?: Readonly<Record<string, string>>;
  onToggle: (id: string) => void;
}) {
  const { scenario, checked, moduleByName, restrictedByName, suiteLabels, onToggle } = props;
  const t = useToolSetupT();
  const snap = useToolRegistrySnapshot();
  const text = resolveScenarioText(scenario, snap, t, suiteLabels);
  const badge = scenarioBadgeState(scenario, moduleByName, restrictedByName, t);

  return (
    <label
      data-testid={`wizard-scenario-${scenario.id}`}
      className={cn(
        "flex cursor-pointer items-start gap-2.5 rounded-xl border p-3 text-[13px] transition-colors",
        checked ? "border-brand bg-brand/5" : "border-line bg-card hover:bg-hover",
      )}
    >
      <input type="checkbox" className="mt-1" checked={checked} onChange={() => onToggle(scenario.id)} />
      <div className="min-w-0 flex-1 space-y-1">
        <div className="flex flex-wrap items-center justify-between gap-1.5">
          <span className="font-medium text-foreground">{text.title}</span>
          <span
            data-testid={`wizard-scenario-status-${scenario.id}`}
            data-ready={badge.ready ? "true" : "false"}
          >
            <StatusPill
              status={badge.ready ? "ready" : "missing"}
              tone={badge.ready ? "ok" : "off"}
              label={badge.label}
            />
          </span>
        </div>
        {text.desc && <div className="text-[12px] text-fg-muted">{text.desc}</div>}
      </div>
    </label>
  );
}

function ModuleOverrideSection(props: {
  candidatePendingModules: readonly CatalogModuleSpec[];
  pendingNames: ReadonlySet<string>;
  requiredByMap: ReadonlyMap<string, string[]>;
  suiteLabels?: Readonly<Record<string, string>>;
  onToggleModule: (modName: string, checked: boolean) => void;
}) {
  const { candidatePendingModules, pendingNames, requiredByMap, suiteLabels, onToggleModule } = props;
  const t = useToolSetupT();
  const [expanded, setExpanded] = useState(false);

  if (candidatePendingModules.length === 0) return null;

  return (
    <div className="space-y-2 rounded-lg border border-line bg-card p-2.5">
      <button
        type="button"
        data-testid="wizard-toggle-module-override"
        aria-expanded={expanded}
        className="flex w-full items-center justify-between gap-2 text-left text-[12px] font-medium text-fg-muted hover:text-foreground"
        onClick={() => setExpanded((prev) => !prev)}
      >
        <span>
          {t("setup.wizard.step2.customizeModules", {
            selected: pendingNames.size,
            total: candidatePendingModules.length,
          })}
        </span>
        {expanded ? <ChevronDown className="size-4" aria-hidden /> : <ChevronRight className="size-4" aria-hidden />}
      </button>
      {expanded && (
        <ul data-testid="wizard-module-override-list" className="max-h-44 space-y-1.5 overflow-y-auto pt-1 pr-1">
          {candidatePendingModules.map((mod) => {
            const checked = pendingNames.has(mod.name);
            const dependents = requiredByMap.get(mod.name) ?? [];
            const locked = checked && dependents.length > 0;
            const hostFound = mod.host_tools_found ?? [];
            return (
              <li
                key={mod.name}
                className="flex items-start justify-between gap-2 rounded-md border border-line bg-surface-2 px-2.5 py-1.5 text-[12px]"
              >
                <label className="flex min-w-0 flex-1 cursor-pointer items-start gap-2">
                  <input
                    type="checkbox"
                    className="mt-0.5"
                    data-testid={`wizard-module-toggle-${mod.name}`}
                    checked={checked}
                    disabled={locked}
                    onChange={(e) => onToggleModule(mod.name, e.target.checked)}
                  />
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="font-medium text-foreground">{displayToolName(mod.name, t, suiteLabels)}</span>
                      <span className="font-mono text-[11px] text-fg-muted">{mod.version}</span>
                      {locked && (
                        <span className="rounded bg-brand/10 px-1.5 py-0.5 text-[10px] text-brand">
                          {t("setup.wizard.step3.requiredBy", {
                            deps: dependents.map((d) => displayToolName(d, t, suiteLabels)).join(", "),
                          })}
                        </span>
                      )}
                    </div>
                    {hostFound.length > 0 && (
                      <div className="text-[11px] text-fg-subtle">
                        {t("setup.wizard.step3.hostPartial", {
                          tools: hostFound.map((n) => displayToolName(n, t, suiteLabels)).join(", "),
                        })}
                      </div>
                    )}
                  </div>
                </label>
                <span className="shrink-0 font-mono text-[11px] text-fg-muted tabular-nums">
                  {formatBytes(mod.size_bytes)}
                </span>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}

function selectedSummaryText(
  pendingCount: number,
  estimatedBytes: number,
  missingRestrictedCount: number,
  t: ReturnType<typeof useToolSetupT>,
): string {
  if (pendingCount > 0 && missingRestrictedCount > 0) {
    return t("setup.wizard.step2.selectedWithRestricted", {
      count: pendingCount,
      size: formatBytes(estimatedBytes),
      restricted: missingRestrictedCount,
    });
  }
  if (pendingCount > 0) {
    return t("setup.wizard.step2.selectedSummary", {
      count: pendingCount,
      size: formatBytes(estimatedBytes),
    });
  }
  if (missingRestrictedCount > 0) {
    return t("setup.wizard.step2.selectedRestrictedOnly", { restricted: missingRestrictedCount });
  }
  return t("setup.wizard.step2.allReadySummary");
}

export type WizardStepScenariosProps = {
  catalog: ToolsCatalog;
  portalTarget?: Element | null;
  selectedScenarios: ReadonlySet<string>;
  restrictedByName: ReadonlyMap<string, RestrictedToolCatalogSpec>;
  candidatePendingModules: readonly CatalogModuleSpec[];
  pendingModules: readonly CatalogModuleSpec[];
  missingRestrictedCount: number;
  requiredByMap: ReadonlyMap<string, string[]>;
  estimatedDownloadBytes: number;
  onScanDirectory: (req: ScanDirRequest) => Promise<ScanDirResponse>;
  onAddCustomScanDir?: (path: string) => Promise<AddScanDirResponse>;
  onRemoveCustomScanDir?: (path: string) => Promise<ScanDirsResponse>;
  onRefreshDiscovery?: () => Promise<RefreshDiscoveryResponse>;
  onAdoptRestricted?: (name: string, req: AdoptRestrictedRequest) => Promise<AdoptRestrictedResponse>;
  onOpenRestricted: (spec: RestrictedToolCatalogSpec) => void;
  onToggleScenario: (id: string) => void;
  onToggleModule: (modName: string, checked: boolean) => void;
  onBack: () => void;
  onNext: () => void;
};

export function WizardStepScenarios(props: WizardStepScenariosProps) {
  const {
    catalog, portalTarget, selectedScenarios, restrictedByName,
    candidatePendingModules, pendingModules, missingRestrictedCount,
    requiredByMap, estimatedDownloadBytes,
    onScanDirectory, onAddCustomScanDir, onRemoveCustomScanDir,
    onRefreshDiscovery, onAdoptRestricted, onOpenRestricted,
    onToggleScenario, onToggleModule, onBack, onNext,
  } = props;
  const t = useToolSetupT();
  const pendingNames = new Set(pendingModules.map((m) => m.name));
  const moduleByName = new Map(catalog.modules.map((m) => [m.name, m]));

  return (
    <div className="space-y-4" data-testid="wizard-step-2">
      <div className="space-y-1">
        <h3 className="text-[15px] font-semibold text-foreground">{t("setup.wizard.step2.title")}</h3>
        <p className="text-[13px] text-fg-muted">{t("setup.wizard.step2.desc")}</p>
      </div>

      <WizardHostSummaryBar
        catalog={catalog}
        pickerContainer={portalTarget}
        onScanDirectory={onScanDirectory}
        onAddCustomScanDir={onAddCustomScanDir}
        onRemoveCustomScanDir={onRemoveCustomScanDir}
        onRefreshDiscovery={onRefreshDiscovery}
        onAdoptRestricted={onAdoptRestricted}
        onOpenRestricted={onOpenRestricted}
      />

      {catalog.managed_install_available ? (
        <>
          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
            {catalog.scenarios.map((sc) => (
              <ScenarioCard
                key={sc.id}
                scenario={sc}
                checked={selectedScenarios.has(sc.id)}
                moduleByName={moduleByName}
                restrictedByName={restrictedByName}
                suiteLabels={catalog.suite_labels}
                onToggle={onToggleScenario}
              />
            ))}
          </div>

          <div
            data-testid="wizard-selected-size"
            className="rounded-lg border border-line bg-surface-2 px-3 py-2 text-[12px] text-foreground tabular-nums"
          >
            {selectedSummaryText(pendingModules.length, estimatedDownloadBytes, missingRestrictedCount, t)}
          </div>

          <ModuleOverrideSection
            candidatePendingModules={candidatePendingModules}
            pendingNames={pendingNames}
            requiredByMap={requiredByMap}
            suiteLabels={catalog.suite_labels}
            onToggleModule={onToggleModule}
          />
        </>
      ) : (
        <div
          data-testid="wizard-unmanaged-hint"
          className="rounded-lg border border-line bg-surface-2 px-3 py-2.5 text-[12px] text-fg-muted"
        >
          {t("setup.wizard.step2.unmanagedHint")}
        </div>
      )}

      <div className="flex justify-between gap-2">
        <Button type="button" variant="outline" size="sm" onClick={onBack}>
          {t("setup.wizard.back")}
        </Button>
        <Button type="button" size="sm" data-testid="wizard-next" onClick={onNext}>
          {t("setup.wizard.next")}
        </Button>
      </div>
    </div>
  );
}
