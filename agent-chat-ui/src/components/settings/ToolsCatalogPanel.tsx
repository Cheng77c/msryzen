"use client";

import React, { useState } from "react";
import { ChevronDown, ChevronRight, RefreshCw } from "lucide-react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { useToolSetup } from "@/hooks/use-tool-setup";
import { useToolSetupT } from "@/i18n/tool-setup";
import {
  collectVendorLicenses,
  formatBytes,
  type CatalogModuleSpec,
  type ResolvedVendorLicense,
  type RestrictedToolCatalogSpec,
} from "@/lib/tool-registry/setup";
import { AcademicProfileDialog } from "./AcademicProfileDialog";
import { RestrictedAcquireDialog } from "./RestrictedAcquireDialog";
import { ScanDirectoryDialog } from "./ScanDirectoryDialog";
import { SetupWizardDialog } from "./SetupWizardDialog";
import { ToolsTaskProgressBanner } from "./ToolsTaskProgressBanner";
import { VendorLicenseChecklist } from "./VendorLicenseChecklist";
import { useModelStatus } from "./model-status-context";
import { StatusPill, type SettingsStatusTone } from "./shared";
import { STRATEGY_ACTION_KEY, describeSetupError, displayToolName } from "./tool-setup-helpers";

type ToolsCatalogPanelProps = {
  pickerContainer?: Element | null;
  readOnly?: boolean;
  onTaskSettled?: () => void;
  onOpenModelSettings?: () => void;
};

type VendorConfirmState = {
  moduleName: string;
  licenses: ResolvedVendorLicense[];
};

function moduleStatusPillProps(
  mod: CatalogModuleSpec,
  t: ReturnType<typeof useToolSetupT>,
): { status: string; tone: SettingsStatusTone; label: string } {
  if (mod.installed) {
    return { status: "installed", tone: "ok", label: t("setup.catalog.installed") };
  }
  if (mod.satisfied_by_host) {
    return { status: "host_ready", tone: "ok", label: t("setup.catalog.hostReady") };
  }
  return { status: "missing", tone: "off", label: t("setup.catalog.notInstalled") };
}

function CatalogModulesGrid({
  modules,
  readOnly,
  busyModule,
  onInstall,
}: {
  modules: readonly CatalogModuleSpec[];
  readOnly: boolean;
  busyModule: string | null;
  onInstall: (mod: CatalogModuleSpec) => void;
}) {
  const t = useToolSetupT();
  if (modules.length === 0) return null;

  return (
    <div className="space-y-2">
      <div className="text-[12px] font-medium text-fg-muted">{t("setup.catalog.modulesTitle")}</div>
      <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
        {modules.map((mod) => {
          const pill = moduleStatusPillProps(mod, t);
          return (
            <div
              key={mod.name}
              data-testid={`catalog-module-${mod.name}`}
              className="flex items-center justify-between gap-2 rounded-lg border border-line bg-surface-2 px-3 py-2 text-[13px]"
            >
              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-medium text-foreground">{displayToolName(mod.name, t)}</span>
                  <span className="font-mono text-[11px] text-fg-muted">
                    {mod.version} · {formatBytes(mod.size_bytes)}
                  </span>
                  <StatusPill status={pill.status} tone={pill.tone} label={pill.label} />
                </div>
                {mod.depends.length > 0 && (
                  <div className="mt-0.5 text-[11px] text-fg-subtle">
                    {t("setup.catalog.depends", {
                      deps: mod.depends.map((dep) => displayToolName(dep, t)).join(", "),
                    })}
                  </div>
                )}
              </div>
              {!readOnly && !mod.installed && (
                <Button
                  type="button"
                  size="sm"
                  variant="outline"
                  disabled={busyModule === mod.name}
                  data-testid={`catalog-install-module-${mod.name}`}
                  onClick={() => onInstall(mod)}
                >
                  {busyModule === mod.name ? t("setup.catalog.installing") : t("setup.catalog.install")}
                </Button>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}

function restrictedStatusPill(
  tool: RestrictedToolCatalogSpec,
  t: ReturnType<typeof useToolSetupT>,
): { status: string; tone: SettingsStatusTone; label: string } {
  if (tool.installed) {
    return {
      status: "installed",
      tone: "ok",
      label: tool.linked ? t("setup.catalog.linked") : t("setup.catalog.installed"),
    };
  }
  if (tool.host_usable || tool.host_matched_path) {
    return { status: "host_ready", tone: "ok", label: t("setup.catalog.hostReady") };
  }
  if (tool.host_mismatch_path) {
    return { status: "mismatch", tone: "warn", label: t("setup.discovery.unverifiedVersion") };
  }
  return { status: "missing", tone: "warn", label: t("setup.catalog.notInstalled") };
}

function CatalogRestrictedGrid({
  restricted,
  readOnly,
  managedAvailable,
  onSelect,
}: {
  restricted: readonly RestrictedToolCatalogSpec[];
  readOnly: boolean;
  managedAvailable: boolean;
  onSelect: (tool: RestrictedToolCatalogSpec) => void;
}) {
  const t = useToolSetupT();
  if (restricted.length === 0) return null;

  return (
    <div className="space-y-2">
      <div className="text-[12px] font-medium text-fg-muted">{t("setup.catalog.restrictedTitle")}</div>
      <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
        {restricted.map((tool) => {
          const pill = restrictedStatusPill(tool, t);
          return (
            <div
              key={tool.name}
              data-testid={`catalog-restricted-${tool.name}`}
              className="flex items-center justify-between gap-2 rounded-lg border border-line bg-surface-2 px-3 py-2 text-[13px]"
            >
              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-medium text-foreground">{displayToolName(tool.name, t)}</span>
                  <span className="font-mono text-[11px] text-fg-muted">{tool.version}</span>
                  <StatusPill status={pill.status} tone={pill.tone} label={pill.label} />
                </div>
                {tool.binary_path && (
                  <div className="mt-0.5 truncate font-mono text-[11px] text-fg-subtle" title={tool.binary_path}>
                    {tool.binary_path}
                  </div>
                )}
              </div>
              {!readOnly && managedAvailable && (
                <Button
                  type="button"
                  size="sm"
                  variant="outline"
                  data-testid={`catalog-acquire-${tool.name}`}
                  onClick={() => onSelect(tool)}
                >
                  {t(STRATEGY_ACTION_KEY[tool.acquire])}
                </Button>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}

function VendorConfirmDialog({
  state,
  accepted,
  busy,
  onToggle,
  onConfirm,
  onClose,
}: {
  state: VendorConfirmState;
  accepted: ReadonlySet<string>;
  busy: boolean;
  onToggle: (id: string, checked: boolean) => void;
  onConfirm: () => void;
  onClose: () => void;
}) {
  const t = useToolSetupT();
  const allConfirmed = state.licenses.every((v) => accepted.has(v.id));

  return (
    <Dialog open onOpenChange={(next) => { if (!next && !busy) onClose(); }}>
      <DialogContent className="h-fit w-[min(34rem,94vw)] gap-3 p-5" data-testid="vendor-confirm-dialog">
        <DialogTitle>{t("setup.catalog.vendorConfirmTitle")}</DialogTitle>
        <DialogDescription className="text-[13px] text-fg-muted">
          {t("setup.catalog.vendorConfirmDesc")}
        </DialogDescription>
        <VendorLicenseChecklist
          licenses={state.licenses}
          accepted={accepted}
          disabled={busy}
          testIdPrefix="catalog-vendor"
          onToggle={onToggle}
        />
        <div className="flex justify-end gap-2">
          <Button type="button" variant="outline" size="sm" disabled={busy} onClick={onClose}>
            {t("setup.restricted.cancel")}
          </Button>
          <Button
            type="button"
            size="sm"
            disabled={!allConfirmed || busy}
            data-testid="catalog-vendor-confirm-submit"
            onClick={onConfirm}
          >
            {t("setup.catalog.vendorConfirmSubmit")}
          </Button>
        </div>
      </DialogContent>
    </Dialog>
  );
}

type CatalogHeaderActionsProps = {
  managedAvailable: boolean;
  isRefreshing: boolean;
  onRefresh: () => void;
  onOpenScan: () => void;
  onOpenProfile: () => void;
  onOpenWizard: () => void;
};

function CatalogHeaderActions({
  managedAvailable,
  isRefreshing,
  onRefresh,
  onOpenScan,
  onOpenProfile,
  onOpenWizard,
}: CatalogHeaderActionsProps) {
  const t = useToolSetupT();
  return (
    <div className="flex flex-wrap gap-1.5">
      <Button
        type="button"
        variant="outline"
        size="sm"
        disabled={isRefreshing}
        data-testid="catalog-refresh-discovery"
        onClick={onRefresh}
      >
        <RefreshCw className={`mr-1 size-3.5 ${isRefreshing ? "animate-spin" : ""}`} aria-hidden />
        {isRefreshing ? t("setup.catalog.refreshingDiscovery") : t("setup.catalog.refreshDiscovery")}
      </Button>
      <Button type="button" variant="outline" size="sm" data-testid="catalog-scan-dir" onClick={onOpenScan}>
        {t("setup.catalog.scanDir")}
      </Button>
      <Button type="button" variant="outline" size="sm" data-testid="catalog-academic-profile" onClick={onOpenProfile}>
        {t("setup.catalog.academicProfile")}
      </Button>
      {managedAvailable && (
        <Button type="button" variant="outline" size="sm" data-testid="catalog-rerun-wizard" onClick={onOpenWizard}>
          {t("setup.catalog.rerunWizard")}
        </Button>
      )}
    </div>
  );
}

type CatalogPanelModalsProps = {
  catalog: NonNullable<ReturnType<typeof useToolSetup>["catalog"]>;
  setup: ReturnType<typeof useToolSetup>;
  modelUsable: boolean;
  pickerContainer?: Element | null;
  scanOpen: boolean;
  profileOpen: boolean;
  wizardOpen: boolean;
  activeRestricted: RestrictedToolCatalogSpec | null;
  vendorConfirm: VendorConfirmState | null;
  acceptedVendors: ReadonlySet<string>;
  busyModule: string | null;
  onToggleVendor: (id: string, checked: boolean) => void;
  onConfirmVendor: (moduleName: string) => void;
  onCloseVendor: () => void;
  onCloseRestricted: () => void;
  onCloseScan: () => void;
  onCloseProfile: () => void;
  onCloseWizard: () => void;
  onOpenModelSettings?: () => void;
};

function CatalogPanelModals(props: CatalogPanelModalsProps) {
  const {
    catalog, setup, modelUsable, pickerContainer, scanOpen, profileOpen, wizardOpen,
    activeRestricted, vendorConfirm, acceptedVendors, busyModule,
    onToggleVendor, onConfirmVendor, onCloseVendor, onCloseRestricted,
    onCloseScan, onCloseProfile, onCloseWizard, onOpenModelSettings,
  } = props;
  return (
    <>
      {vendorConfirm && (
        <VendorConfirmDialog
          state={vendorConfirm} accepted={acceptedVendors} busy={Boolean(busyModule)}
          onToggle={onToggleVendor} onClose={onCloseVendor}
          onConfirm={() => onConfirmVendor(vendorConfirm.moduleName)}
        />
      )}
      {activeRestricted && (
        <RestrictedAcquireDialog
          tool={activeRestricted} modules={catalog.modules} academicProfile={setup.academicProfile}
          pickerContainer={pickerContainer} onClose={onCloseRestricted} onAcquire={setup.acquireRestricted}
        />
      )}
      <ScanDirectoryDialog
        open={scanOpen}
        defaultDirs={catalog.discovery?.default_dirs} customDirs={catalog.discovery?.custom_dirs}
        pickerContainer={pickerContainer}
        onScan={setup.scanDirectory} onAdopt={setup.adoptRestricted}
        onAddCustomScanDir={setup.addCustomScanDir} onRemoveCustomScanDir={setup.removeCustomScanDir}
        onClose={onCloseScan}
      />
      <AcademicProfileDialog
        open={profileOpen} initialProfile={setup.academicProfile}
        onClose={onCloseProfile} onSave={setup.updateAcademicProfile}
      />
      {wizardOpen && (
        <SetupWizardDialog
          open catalog={catalog} academicProfile={setup.academicProfile} modelUsable={modelUsable}
          tasks={setup.tasks} pickerContainer={pickerContainer}
          onOpenModelSettings={() => { onCloseWizard(); onOpenModelSettings?.(); }}
          onInstallModules={setup.installModules} onAcquireRestricted={setup.acquireRestricted}
          onAdoptRestricted={setup.adoptRestricted}
          onAdoptDetectedRestricted={setup.adoptDetectedRestricted}
          onRequestNesvilabBatchCodes={setup.requestNesvilabBatchCodes}
          onScanDirectory={setup.scanDirectory} onAddCustomScanDir={setup.addCustomScanDir}
          onRemoveCustomScanDir={setup.removeCustomScanDir} onRefreshDiscovery={setup.refreshDiscovery}
          onClose={onCloseWizard}
          onCompleteWizard={async () => { await setup.setWizardCompleted(true); }}
        />
      )}
    </>
  );
}

export function ToolsCatalogPanel({
  pickerContainer,
  readOnly = false,
  onTaskSettled,
  onOpenModelSettings,
}: ToolsCatalogPanelProps) {
  const t = useToolSetupT();
  const { usable: modelUsable } = useModelStatus();
  const setup = useToolSetup({ onTaskSettled });
  const [expanded, setExpanded] = useState(true);
  const [scanOpen, setScanOpen] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);
  const [wizardOpen, setWizardOpen] = useState(false);
  const [activeRestricted, setActiveRestricted] = useState<RestrictedToolCatalogSpec | null>(null);
  const [vendorConfirm, setVendorConfirm] = useState<VendorConfirmState | null>(null);
  const [acceptedVendors, setAcceptedVendors] = useState<Set<string>>(() => new Set());
  const [busyModule, setBusyModule] = useState<string | null>(null);
  const [refreshingDiscovery, setRefreshingDiscovery] = useState(false);

  if (!setup.catalogLoaded || setup.catalog === null) return null;
  const catalog = setup.catalog;

  const handleRefreshDiscovery = async () => {
    if (refreshingDiscovery || setup.discoveryScanning) return;
    setRefreshingDiscovery(true);
    try {
      await setup.refreshDiscovery();
    } catch (err) {
      toast.error(describeSetupError(err, t).message);
    } finally {
      setRefreshingDiscovery(false);
    }
  };

  const runModuleInstall = async (moduleName: string, vendorIds: string[]) => {
    setBusyModule(moduleName);
    try {
      await setup.installModules({ modules: [moduleName], accepted_vendor_licenses: vendorIds });
      setVendorConfirm(null);
      setAcceptedVendors(new Set());
    } catch (err) {
      toast.error(describeSetupError(err, t).message);
    } finally {
      setBusyModule(null);
    }
  };

  const handleInstallModuleClick = (mod: CatalogModuleSpec) => {
    const required = collectVendorLicenses(catalog.modules, [mod.name]);
    if (required.length > 0) {
      setAcceptedVendors(new Set());
      setVendorConfirm({ moduleName: mod.name, licenses: required });
      return;
    }
    void runModuleInstall(mod.name, []);
  };

  const toggleVendor = (id: string, checked: boolean) => {
    setAcceptedVendors((prev) => {
      const next = new Set(prev);
      if (checked) next.add(id);
      else next.delete(id);
      return next;
    });
  };

  return (
    <section data-testid="tools-catalog-panel" className="shrink-0 space-y-2.5 rounded-xl border border-line bg-card p-3.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Button
            type="button" variant="ghost" size="sm" className="h-7 px-1.5"
            aria-expanded={expanded} data-testid="catalog-toggle-collapse"
            onClick={() => setExpanded((prev) => !prev)}
          >
            {expanded ? <ChevronDown className="size-4" aria-hidden /> : <ChevronRight className="size-4" aria-hidden />}
            <span className="sr-only">{expanded ? t("setup.catalog.collapse") : t("setup.catalog.expand")}</span>
          </Button>
          <div>
            <h3 className="text-[14px] font-semibold text-foreground">{t("setup.catalog.title")}</h3>
            <p className="text-[12px] text-fg-muted">{t("setup.catalog.subtitle")}</p>
          </div>
        </div>
        {!readOnly && (
          <CatalogHeaderActions
            managedAvailable={catalog.managed_install_available}
            isRefreshing={refreshingDiscovery || setup.discoveryScanning}
            onRefresh={() => void handleRefreshDiscovery()}
            onOpenScan={() => setScanOpen(true)}
            onOpenProfile={() => setProfileOpen(true)}
            onOpenWizard={() => setWizardOpen(true)}
          />
        )}
      </div>

      <ToolsTaskProgressBanner tasks={setup.tasks} onCancel={setup.cancelTask} />

      {expanded && (
        <div data-testid="tools-catalog-body" className="max-h-56 space-y-3 overflow-y-auto pr-1">
          {!catalog.managed_install_available && (
            <div className="rounded-lg border border-line bg-surface-2 px-3 py-2 text-[12px] text-fg-muted">
              {t("setup.catalog.managedUnavailable")}
            </div>
          )}
          {catalog.managed_install_available && (
            <CatalogModulesGrid modules={catalog.modules} readOnly={readOnly} busyModule={busyModule} onInstall={handleInstallModuleClick} />
          )}
          <CatalogRestrictedGrid
            restricted={catalog.restricted} readOnly={readOnly}
            managedAvailable={catalog.managed_install_available} onSelect={setActiveRestricted}
          />
        </div>
      )}

      <CatalogPanelModals
        catalog={catalog}
        setup={setup}
        modelUsable={modelUsable}
        pickerContainer={pickerContainer}
        scanOpen={scanOpen}
        profileOpen={profileOpen}
        wizardOpen={wizardOpen}
        activeRestricted={activeRestricted}
        vendorConfirm={vendorConfirm}
        acceptedVendors={acceptedVendors}
        busyModule={busyModule}
        onToggleVendor={toggleVendor}
        onConfirmVendor={(modName) => void runModuleInstall(modName, [...acceptedVendors])}
        onCloseVendor={() => setVendorConfirm(null)}
        onCloseRestricted={() => setActiveRestricted(null)}
        onCloseScan={() => setScanOpen(false)}
        onCloseProfile={() => setProfileOpen(false)}
        onCloseWizard={() => setWizardOpen(false)}
        onOpenModelSettings={onOpenModelSettings}
      />
    </section>
  );
}
