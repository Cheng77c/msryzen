"use client";

import React, { useContext, useEffect, useMemo, useRef, useState } from "react";
import type { Message } from "@langchain/langgraph-sdk";
import { FolderSearch, RefreshCw, Wrench } from "lucide-react";
import { toast } from "sonner";
import { v4 as uuidv4 } from "uuid";

import { GuidedTasksSection } from "@/components/settings/GuidedTaskPanel";
import { RestrictedAcquireDialog } from "@/components/settings/RestrictedAcquireDialog";
import { ScanDirectoryDialog } from "@/components/settings/ScanDirectoryDialog";
import { ToolsTaskProgressBanner } from "@/components/settings/ToolsTaskProgressBanner";
import { StatusPill } from "@/components/settings/shared";
import { describeSetupError } from "@/components/settings/tool-setup-helpers";
import { browseThreadId } from "@/components/thread/shell/tabs/lib/list-dir";
import { Button } from "@/components/ui/button";
import { useToolSetup } from "@/hooks/use-tool-setup";
import { useToolSetupT } from "@/i18n/tool-setup";
import { isParamsReviewInterrupt } from "@/lib/params-review-interrupt";
import { registryCache } from "@/lib/tool-registry/registry";
import {
  collectVendorLicenses,
  type AddScanDirResponse,
  type CatalogModuleSpec,
  type RestrictedAcquireRequest,
  type RestrictedToolCatalogSpec,
  type ScanDirRequest,
  type ScanDirResponse,
  type ScanDirsResponse,
  type ToolSetupError,
  type ToolTaskSnapshot,
  type ToolsCatalog,
} from "@/lib/tool-registry/setup";
import type { AdoptRestrictedRequest, AdoptRestrictedResponse } from "@/lib/tool-registry/setup-adopt";
import { useToolRegistry } from "@/lib/tool-registry/useToolRegistry";
import StreamContext from "@/providers/Stream";
import {
  CardPlaceholder,
  ContinueFooter,
  ModuleRow,
  ToolRow,
  VendorConfirmModal,
  type VendorConfirmState,
} from "./ToolSetupCardParts";
import { resolveCardState, type ResolvedCardState } from "./tool-setup-card-helpers";

export type ToolSetupCardProps = {
  tools?: string[];
  modules?: string[];
  context?: string;
};

type CardBodyProps = {
  catalog: ToolsCatalog;
  resolved: ResolvedCardState;
  contextNote: string;
  refreshError: ToolSetupError | null;
  busyModule: string | null;
  adoptingTool: string | null;
  continueDisabled: boolean;
  continueSubmitted: boolean;
  onRetryRefresh: () => void;
  onInstallModule: (mod: CatalogModuleSpec) => void;
  onAcquireRestricted: (spec: RestrictedToolCatalogSpec) => void;
  onAdoptRestricted: (spec: RestrictedToolCatalogSpec) => void;
  onCancelTask: (taskId: string) => Promise<unknown> | void;
  onOpenScan: () => void;
  onContinue: () => void;
};

function CardBody(props: CardBodyProps) {
  const {
    catalog,
    resolved,
    contextNote,
    refreshError,
    busyModule,
    adoptingTool,
    continueDisabled,
    continueSubmitted,
    onRetryRefresh,
    onInstallModule,
    onAcquireRestricted,
    onAdoptRestricted,
    onCancelTask,
    onOpenScan,
    onContinue,
  } = props;
  const t = useToolSetupT();
  const hasItems = resolved.modules.length > 0 || resolved.tools.length > 0;

  return (
    <section
      data-testid="block-tool-setup-card"
      className="space-y-3 rounded-lg border border-line bg-card p-3.5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <Wrench className="size-4 shrink-0 text-brand" aria-hidden />
          <h4 className="text-sm font-semibold text-foreground">{t("setup.card.title")}</h4>
          {resolved.allReady && (
            <span data-testid="setup-card-all-ready">
              <StatusPill status="ready" tone="ok" label={t("setup.card.allReadyBadge")} />
            </span>
          )}
        </div>
        <Button
          type="button"
          size="sm"
          variant="outline"
          data-testid="setup-card-scan-dir"
          onClick={onOpenScan}
        >
          <FolderSearch className="mr-1.5 size-3.5" aria-hidden />
          {t("setup.catalog.scanDir")}
        </Button>
      </div>

      {contextNote && <p className="text-[13px] text-fg-muted">{contextNote}</p>}

      {refreshError && (
        <div
          role="alert"
          data-testid="setup-card-refresh-error"
          className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-destructive/30 bg-destructive/10 px-3 py-2 text-[12px] text-destructive"
        >
          <span>{describeSetupError(refreshError, t).message}</span>
          <Button
            type="button"
            size="sm"
            variant="outline"
            data-testid="setup-card-refresh-retry"
            onClick={onRetryRefresh}
          >
            <RefreshCw className="mr-1.5 size-3.5" aria-hidden />
            {t("setup.card.retryLoad")}
          </Button>
        </div>
      )}

      {!catalog.managed_install_available && (
        <div
          data-testid="setup-card-unmanaged-notice"
          className="rounded-lg border border-line bg-surface-2 px-3 py-2 text-[12px] text-fg-muted"
        >
          {t("setup.card.managedUnavailable")}
        </div>
      )}

      <ToolsTaskProgressBanner tasks={resolved.relevantTasks} onCancel={onCancelTask} />

      {resolved.modules.length > 0 && (
        <div className="space-y-1.5">
          <div className="text-[12px] font-medium text-fg-muted">
            {t("setup.card.modulesHeading")}
          </div>
          <div className="space-y-1.5">
            {resolved.modules.map((item) => (
              <ModuleRow
                key={item.id}
                item={item}
                managedAvailable={catalog.managed_install_available}
                busyModule={busyModule}
                onInstall={onInstallModule}
              />
            ))}
          </div>
        </div>
      )}

      {resolved.tools.length > 0 && (
        <div className="space-y-1.5">
          <div className="text-[12px] font-medium text-fg-muted">
            {t("setup.card.toolsHeading")}
          </div>
          <div className="space-y-1.5">
            {resolved.tools.map((item) => (
              <ToolRow
                key={item.id}
                item={item}
                managedAvailable={catalog.managed_install_available}
                busyModule={busyModule}
                adoptingTool={adoptingTool}
                onAcquire={onAcquireRestricted}
                onAdopt={onAdoptRestricted}
                onInstallModule={onInstallModule}
              />
            ))}
          </div>
        </div>
      )}

      {!hasItems && !resolved.allReady && (
        <p className="text-[12px] text-fg-muted">{t("setup.card.noCatalogItems")}</p>
      )}

      {resolved.allReady && (
        <ContinueFooter
          disabled={continueDisabled}
          submitted={continueSubmitted}
          onContinue={onContinue}
        />
      )}
    </section>
  );
}

type CardModalsProps = {
  catalog: ToolsCatalog;
  vendorConfirm: VendorConfirmState | null;
  acceptedVendors: ReadonlySet<string>;
  busyVendor: boolean;
  activeRestricted: RestrictedToolCatalogSpec | null;
  scanOpen: boolean;
  onToggleVendor: (id: string, checked: boolean) => void;
  onCloseVendor: () => void;
  onConfirmVendor: () => void;
  onCloseRestricted: () => void;
  onCloseScan: () => void;
  onAcquire: (name: string, req: RestrictedAcquireRequest) => Promise<ToolTaskSnapshot>;
  onStartGuided: (suites: string[]) => Promise<ToolTaskSnapshot>;
  onAdopt: (name: string, req: AdoptRestrictedRequest) => Promise<AdoptRestrictedResponse>;
  onScan: (req: ScanDirRequest) => Promise<ScanDirResponse>;
  onAddCustomScanDir: (path: string) => Promise<AddScanDirResponse>;
  onRemoveCustomScanDir: (path: string) => Promise<ScanDirsResponse>;
};

function CardModals(props: CardModalsProps) {
  const {
    catalog,
    vendorConfirm,
    acceptedVendors,
    busyVendor,
    activeRestricted,
    scanOpen,
    onToggleVendor,
    onCloseVendor,
    onConfirmVendor,
    onCloseRestricted,
    onCloseScan,
    onAcquire,
    onStartGuided,
    onAdopt,
    onScan,
    onAddCustomScanDir,
    onRemoveCustomScanDir,
  } = props;

  return (
    <>
      {vendorConfirm && (
        <VendorConfirmModal
          state={vendorConfirm}
          accepted={acceptedVendors}
          busy={busyVendor}
          onToggle={onToggleVendor}
          onClose={onCloseVendor}
          onConfirm={onConfirmVendor}
        />
      )}
      {activeRestricted && (
        <RestrictedAcquireDialog
          tool={activeRestricted}
          modules={catalog.modules}
          onClose={onCloseRestricted}
          onAcquire={onAcquire}
          onStartGuided={onStartGuided}
        />
      )}
      <ScanDirectoryDialog
        open={scanOpen}
        defaultDirs={catalog.discovery?.default_dirs}
        customDirs={catalog.discovery?.custom_dirs}
        onScan={onScan}
        onAdopt={onAdopt}
        onAddCustomScanDir={onAddCustomScanDir}
        onRemoveCustomScanDir={onRemoveCustomScanDir}
        onClose={onCloseScan}
      />
    </>
  );
}

const SUBMIT_IDLE_RESET_MS = 1500;

const resolveActiveThreadId = (): string | null => {
  const fromUrl = typeof window !== "undefined" ? browseThreadId() : null;
  return fromUrl ?? registryCache.threadId;
};

function useContinueSubmit(continueMessage: string) {
  const stream = useContext(StreamContext);
  const [submitted, setSubmitted] = useState(false);
  const isLoadingRef = useRef(Boolean(stream?.isLoading));
  isLoadingRef.current = Boolean(stream?.isLoading);
  const prevLoadingRef = useRef(isLoadingRef.current);
  const resetTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    const isLoading = Boolean(stream?.isLoading);
    if (isLoading && resetTimerRef.current) {
      clearTimeout(resetTimerRef.current);
      resetTimerRef.current = null;
    }
    if (prevLoadingRef.current && !isLoading) {
      setSubmitted(false);
    }
    prevLoadingRef.current = isLoading;
  }, [stream?.isLoading]);

  useEffect(() => {
    return () => {
      if (resetTimerRef.current) clearTimeout(resetTimerRef.current);
    };
  }, []);

  const disabled =
    !stream || stream.isLoading || submitted || isParamsReviewInterrupt(stream.interrupt);

  const onContinue = () => {
    if (!stream || disabled) return;
    setSubmitted(true);
    const msg: Message = { id: uuidv4(), type: "human", content: continueMessage };
    const scheduleIdleReset = () => {
      if (resetTimerRef.current) clearTimeout(resetTimerRef.current);
      resetTimerRef.current = setTimeout(() => {
        resetTimerRef.current = null;
        if (!isLoadingRef.current) setSubmitted(false);
      }, SUBMIT_IDLE_RESET_MS);
    };
    try {
      const result = stream.submit(
        { messages: [msg] },
        {
          streamMode: ["values"],
          streamSubgraphs: true,
          streamResumable: true,
          optimisticValues: (prev) => ({
            ...prev,
            messages: [...(prev.messages ?? []), msg],
          }),
        },
      );
      void Promise.resolve(result).then(scheduleIdleReset, () => setSubmitted(false));
    } catch {
      setSubmitted(false);
    }
  };

  return { disabled, submitted, onContinue };
}

export function ToolSetupCard(props: ToolSetupCardProps) {
  const { tools, modules, context } = props;
  const t = useToolSetupT();
  const setup = useToolSetup();
  const registry = useToolRegistry(resolveActiveThreadId());
  const { disabled: continueDisabled, submitted: continueSubmitted, onContinue: handleContinue } =
    useContinueSubmit(t("setup.card.continueMessage"));

  const [scanOpen, setScanOpen] = useState(false);
  const [activeRestricted, setActiveRestricted] = useState<RestrictedToolCatalogSpec | null>(null);
  const [vendorConfirm, setVendorConfirm] = useState<VendorConfirmState | null>(null);
  const [acceptedVendors, setAcceptedVendors] = useState<Set<string>>(() => new Set());
  const [busyModule, setBusyModule] = useState<string | null>(null);
  const [adoptingTool, setAdoptingTool] = useState<string | null>(null);

  const resolved = useMemo(() => {
    if (!setup.catalog) return null;
    return resolveCardState({
      catalog: setup.catalog,
      tasks: setup.tasks,
      registryTools: registry.tools,
      requestedModules: modules,
      requestedTools: tools,
    });
  }, [setup.catalog, setup.tasks, registry.tools, modules, tools]);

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

  const handleInstallModule = (mod: CatalogModuleSpec) => {
    if (!setup.catalog) return;
    const required = collectVendorLicenses(setup.catalog.modules, [mod.name]);
    if (required.length > 0) {
      setAcceptedVendors(new Set());
      setVendorConfirm({ moduleName: mod.name, licenses: required });
      return;
    }
    void runModuleInstall(mod.name, []);
  };

  const handleAdoptRestricted = async (spec: RestrictedToolCatalogSpec) => {
    if (!spec.host_matched_path || adoptingTool !== null) return;
    setAdoptingTool(spec.name);
    try {
      await setup.adoptRestricted(spec.name, { path: spec.host_matched_path });
    } catch (err) {
      toast.error(describeSetupError(err, t).message);
    } finally {
      setAdoptingTool(null);
    }
  };

  const toggleVendor = (id: string, checked: boolean) => {
    setAcceptedVendors((prev) => {
      const next = new Set(prev);
      if (checked) next.add(id);
      else next.delete(id);
      return next;
    });
  };

  const waitingForRegistry =
    registry.loading &&
    Boolean(tools?.length) &&
    resolved !== null &&
    resolved.tools.some((item) => item.status === "unknown");

  if (!setup.catalogLoaded || !setup.catalog || !resolved || waitingForRegistry) {
    return (
      <CardPlaceholder
        loading={!setup.catalogLoaded || setup.loading || waitingForRegistry}
        onRetry={() => void setup.refreshAll()}
      />
    );
  }

  return (
    <>
      <CardBody
        catalog={setup.catalog}
        resolved={resolved}
        contextNote={context?.trim() ?? ""}
        refreshError={setup.error}
        busyModule={busyModule}
        adoptingTool={adoptingTool}
        continueDisabled={continueDisabled}
        continueSubmitted={continueSubmitted}
        onRetryRefresh={() => void setup.refreshAll()}
        onInstallModule={handleInstallModule}
        onAcquireRestricted={setActiveRestricted}
        onAdoptRestricted={(spec) => void handleAdoptRestricted(spec)}
        onCancelTask={setup.cancelTask}
        onOpenScan={() => setScanOpen(true)}
        onContinue={handleContinue}
      />
      <GuidedTasksSection tasks={setup.tasks} onResume={setup.resumeGuidedTask} onCancel={setup.cancelTask} />
      <CardModals
        catalog={setup.catalog}
        vendorConfirm={vendorConfirm}
        acceptedVendors={acceptedVendors}
        busyVendor={Boolean(busyModule)}
        activeRestricted={activeRestricted}
        scanOpen={scanOpen}
        onToggleVendor={toggleVendor}
        onCloseVendor={() => setVendorConfirm(null)}
        onConfirmVendor={() => {
          if (vendorConfirm) void runModuleInstall(vendorConfirm.moduleName, [...acceptedVendors]);
        }}
        onCloseRestricted={() => setActiveRestricted(null)}
        onCloseScan={() => setScanOpen(false)}
        onAcquire={setup.acquireRestricted}
        onStartGuided={setup.startGuidedBatch}
        onAdopt={setup.adoptRestricted}
        onScan={setup.scanDirectory}
        onAddCustomScanDir={setup.addCustomScanDir}
        onRemoveCustomScanDir={setup.removeCustomScanDir}
      />
    </>
  );
}
