"use client";

import React, { useMemo, useState } from "react";
import { ExternalLink } from "lucide-react";

import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { useToolSetupT } from "@/i18n/tool-setup";
import {
  collectVendorLicenses,
  isRequestCodeResponse,
  isSafeHttpUrl,
  type AcademicProfile,
  type CatalogModuleSpec,
  type RequestCodeResponse,
  type RestrictedAcquireRequest,
  type RestrictedToolCatalogSpec,
  type ToolTaskSnapshot,
} from "@/lib/tool-registry/setup";
import { cn } from "@/lib/utils";
import {
  DirectOrUrlAcquireForm,
  LocalImportAcquireForm,
  NesvilabAcquireForm,
} from "./RestrictedAcquireForms";
import {
  describeSetupError,
  displayToolName,
  type ActionableSetupError,
} from "./tool-setup-helpers";

type RestrictedAcquireDialogProps = {
  tool: RestrictedToolCatalogSpec;
  modules: readonly CatalogModuleSpec[];
  academicProfile: AcademicProfile | null;
  pickerContainer?: Element | null;
  onClose: () => void;
  onAcquire: (
    name: string,
    req: RestrictedAcquireRequest,
  ) => Promise<ToolTaskSnapshot | RequestCodeResponse>;
};

function AcquireErrorAlert({
  error,
  fallbackOfficialUrl,
}: {
  error: ActionableSetupError;
  fallbackOfficialUrl: string | null;
}) {
  const t = useToolSetupT();
  const href = error.officialUrl ?? fallbackOfficialUrl;
  return (
    <div
      role="alert"
      data-testid="restricted-acquire-error"
      className="space-y-1 rounded-lg border border-destructive/30 bg-destructive/10 p-3 text-[13px]"
    >
      {error.code && (
        <div className="font-mono text-[12px] text-destructive">
          {t("setup.error.codeLabel", { code: error.code })}
        </div>
      )}
      <div className="text-destructive">{error.message}</div>
      {error.nextStep && <div className="text-[12px] text-fg-muted">{error.nextStep}</div>}
      {href && (
        <a
          href={href}
          target="_blank"
          rel="noreferrer noopener"
          data-testid="restricted-error-official-link"
          className="inline-flex items-center gap-1 text-[12px] text-brand underline"
        >
          {t("setup.restricted.officialLink")}
          <ExternalLink className="size-3" aria-hidden />
        </a>
      )}
    </div>
  );
}

function AcquireDialogLinks({ tool }: { tool: RestrictedToolCatalogSpec }) {
  const t = useToolSetupT();
  return (
    <DialogDescription className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[13px] text-fg-muted">
      <span>{t("setup.restricted.version", { version: tool.version })}</span>
      {isSafeHttpUrl(tool.official_url) && (
        <a
          href={tool.official_url}
          target="_blank"
          rel="noreferrer noopener"
          className="inline-flex items-center gap-1 text-brand underline"
        >
          {t("setup.restricted.officialLink")}
          <ExternalLink className="size-3" aria-hidden />
        </a>
      )}
      {isSafeHttpUrl(tool.license_url) && (
        <a
          href={tool.license_url}
          target="_blank"
          rel="noreferrer noopener"
          className="inline-flex items-center gap-1 text-brand underline"
        >
          {t("setup.restricted.licenseLink")}
          <ExternalLink className="size-3" aria-hidden />
        </a>
      )}
    </DialogDescription>
  );
}

function AcquireModeTabs({
  tab,
  onSelect,
}: {
  tab: "online" | "local";
  onSelect: (next: "online" | "local") => void;
}) {
  const t = useToolSetupT();
  return (
    <div className="inline-flex w-fit rounded-lg bg-muted p-0.5" role="tablist">
      {(["online", "local"] as const).map((id) => (
        <button
          key={id}
          type="button"
          role="tab"
          aria-selected={tab === id}
          data-testid={`restricted-tab-${id}`}
          onClick={() => onSelect(id)}
          className={cn(
            "rounded-md px-3 py-1 text-[13px] text-fg-muted transition-colors",
            tab === id && "bg-card font-medium text-foreground shadow-xs",
          )}
        >
          {t(id === "online" ? "setup.restricted.tabOnline" : "setup.restricted.tabLocal")}
        </button>
      ))}
    </div>
  );
}

export function RestrictedAcquireDialog({
  tool,
  modules,
  academicProfile,
  pickerContainer,
  onClose,
  onAcquire,
}: RestrictedAcquireDialogProps) {
  const t = useToolSetupT();
  const hasOnlineMode = tool.acquire !== "import";
  const [tab, setTab] = useState<"online" | "local">(hasOnlineMode ? "online" : "local");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<ActionableSetupError | null>(null);
  const [acceptedVendors, setAcceptedVendors] = useState<Set<string>>(() => new Set());
  const [contentEl, setContentEl] = useState<HTMLDivElement | null>(null);

  const vendorLicenses = useMemo(
    () => collectVendorLicenses(modules, tool.requires),
    [modules, tool.requires],
  );

  const toggleVendor = (id: string, checked: boolean) => {
    setAcceptedVendors((prev) => {
      const next = new Set(prev);
      if (checked) next.add(id);
      else next.delete(id);
      return next;
    });
  };

  const handleRequestCode = async (req: RestrictedAcquireRequest): Promise<string | null> => {
    setBusy(true);
    setError(null);
    try {
      const res = await onAcquire(tool.name, req);
      return isRequestCodeResponse(res) ? res.email : "";
    } catch (err) {
      setError(describeSetupError(err, t));
      return null;
    } finally {
      setBusy(false);
    }
  };

  const handleTaskSubmit = async (req: RestrictedAcquireRequest): Promise<void> => {
    setBusy(true);
    setError(null);
    try {
      await onAcquire(tool.name, req);
      onClose();
    } catch (err) {
      setError(describeSetupError(err, t));
    } finally {
      setBusy(false);
    }
  };

  const fallbackOfficial = isSafeHttpUrl(tool.official_url) ? tool.official_url : null;

  return (
    <Dialog open onOpenChange={(next) => { if (!next && !busy) onClose(); }}>
      <DialogContent
        ref={setContentEl}
        className="max-h-[86dvh] w-[min(38rem,94vw)] gap-3 overflow-y-auto p-5"
        data-testid="restricted-acquire-dialog"
      >
        <DialogTitle>{t("setup.restricted.title", { tool: displayToolName(tool.name) })}</DialogTitle>
        <AcquireDialogLinks tool={tool} />
        {hasOnlineMode && (
          <AcquireModeTabs tab={tab} onSelect={(next) => { setTab(next); setError(null); }} />
        )}
        {error && <AcquireErrorAlert error={error} fallbackOfficialUrl={fallbackOfficial} />}
        {tab === "local" && (
          <LocalImportAcquireForm
            tool={tool}
            busy={busy}
            pickerContainer={contentEl ?? pickerContainer}
            vendorLicenses={vendorLicenses}
            acceptedVendors={acceptedVendors}
            onToggleVendor={toggleVendor}
            onSubmit={handleTaskSubmit}
            onCancel={onClose}
          />
        )}
        {tab === "online" && tool.acquire === "nesvilab_upgrader" && (
          <NesvilabAcquireForm
            tool={tool}
            initialProfile={academicProfile}
            busy={busy}
            vendorLicenses={vendorLicenses}
            acceptedVendors={acceptedVendors}
            onToggleVendor={toggleVendor}
            onRequestCode={handleRequestCode}
            onDownload={handleTaskSubmit}
            onCancel={onClose}
          />
        )}
        {tab === "online" && tool.acquire !== "nesvilab_upgrader" && (
          <DirectOrUrlAcquireForm
            tool={tool}
            mode={tool.acquire === "url_or_import" ? "url" : "direct_license"}
            busy={busy}
            vendorLicenses={vendorLicenses}
            acceptedVendors={acceptedVendors}
            onToggleVendor={toggleVendor}
            onSubmit={handleTaskSubmit}
            onCancel={onClose}
          />
        )}
      </DialogContent>
    </Dialog>
  );
}
