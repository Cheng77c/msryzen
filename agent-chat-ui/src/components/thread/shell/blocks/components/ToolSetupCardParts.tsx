"use client";

import React from "react";
import { CheckCircle2, Loader2, RefreshCw } from "lucide-react";

import { VendorLicenseChecklist } from "@/components/settings/VendorLicenseChecklist";
import { StatusPill, type SettingsStatusTone } from "@/components/settings/shared";
import { STRATEGY_ACTION_KEY, displayToolName } from "@/components/settings/tool-setup-helpers";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { useToolSetupT, type ToolSetupKey } from "@/i18n/tool-setup";
import {
  formatBytes,
  type CatalogModuleSpec,
  type ResolvedVendorLicense,
  type RestrictedToolCatalogSpec,
} from "@/lib/tool-registry/setup";
import type {
  CardItemStatus,
  ResolvedModuleItem,
  ResolvedToolItem,
} from "./tool-setup-card-helpers";

export type VendorConfirmState = {
  moduleName: string;
  licenses: ResolvedVendorLicense[];
};

const STATUS_META: Record<CardItemStatus, { tone: SettingsStatusTone; key: ToolSetupKey }> = {
  ready: { tone: "ok", key: "setup.card.statusReady" },
  missing: { tone: "warn", key: "setup.card.statusMissing" },
  installing: { tone: "warn", key: "setup.card.statusInstalling" },
  failed: { tone: "error", key: "setup.card.statusFailed" },
  unknown: { tone: "off", key: "setup.card.statusUnknown" },
};

function ItemStatusPill({ status, linked = false }: { status: CardItemStatus; linked?: boolean }) {
  const t = useToolSetupT();
  const meta = STATUS_META[status];
  const label = status === "ready" && linked ? t("setup.catalog.linked") : t(meta.key);
  return <StatusPill status={status} tone={meta.tone} label={label} />;
}

export type ModuleRowProps = {
  item: ResolvedModuleItem;
  managedAvailable: boolean;
  busyModule: string | null;
  onInstall: (mod: CatalogModuleSpec) => void;
};

export function ModuleRow({ item, managedAvailable, busyModule, onInstall }: ModuleRowProps) {
  const t = useToolSetupT();
  const spec = item.spec;
  const canInstall =
    managedAvailable &&
    spec !== null &&
    !spec.installed &&
    item.status !== "installing" &&
    item.status !== "ready";
  const submitting = spec !== null && busyModule === spec.name;

  return (
    <div
      data-testid={`setup-card-module-${item.id}`}
      className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-line bg-surface-2 px-3 py-2 text-[13px]"
    >
      <div className="min-w-0 flex-1">
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-medium text-foreground">
            {displayToolName(spec?.name ?? item.id, t)}
          </span>
          {spec && (
            <span className="font-mono text-[11px] text-fg-muted">
              {spec.version} · {formatBytes(spec.size_bytes)}
            </span>
          )}
          <ItemStatusPill status={item.status} />
        </div>
        {!spec && managedAvailable && (
          <div className="mt-0.5 text-[11px] text-fg-muted">{t("setup.card.unknownHint")}</div>
        )}
      </div>
      {canInstall && spec && (
        <Button
          type="button"
          size="sm"
          variant="outline"
          disabled={submitting}
          data-testid={`setup-card-install-module-${item.id}`}
          onClick={() => onInstall(spec)}
        >
          {submitting ? t("setup.catalog.installing") : t("setup.catalog.install")}
        </Button>
      )}
    </div>
  );
}

function ToolRowHint({ item }: { item: ResolvedToolItem }) {
  const t = useToolSetupT();
  const reason = item.status !== "ready" ? item.registryTool?.unavailable_reason : null;
  const providerLine = item.providerModule
    ? t("setup.card.providedByModule", { module: displayToolName(item.providerModule.name, t) })
    : null;
  if (!providerLine && !reason && item.status !== "unknown") return null;

  return (
    <div className="mt-0.5 space-y-0.5 text-[11px]">
      {providerLine && <div className="text-fg-subtle">{providerLine}</div>}
      {reason && <div className="text-fg-muted">{reason}</div>}
      {item.status === "unknown" && (
        <div className="text-fg-muted">{t("setup.card.unknownHint")}</div>
      )}
    </div>
  );
}

export type ToolRowProps = {
  item: ResolvedToolItem;
  managedAvailable: boolean;
  busyModule: string | null;
  adoptingTool: string | null;
  onAcquire: (spec: RestrictedToolCatalogSpec) => void;
  onAdopt: (spec: RestrictedToolCatalogSpec) => void;
  onInstallModule: (mod: CatalogModuleSpec) => void;
};

function ToolRowAction({
  item,
  managedAvailable,
  busyModule,
  adoptingTool,
  onAcquire,
  onAdopt,
  onInstallModule,
}: ToolRowProps) {
  const t = useToolSetupT();
  if (item.status === "installing" || item.status === "ready") return null;
  if (item.restricted) {
    const spec = item.restricted;
    const canAdoptLocal = Boolean(spec.host_matched_path) && !spec.installed;
    if (!canAdoptLocal && !managedAvailable) return null;
    const adopting = adoptingTool === spec.name;
    return (
      <div className="flex flex-wrap gap-1.5">
        {canAdoptLocal && (
          <Button
            type="button"
            size="sm"
            disabled={adoptingTool !== null}
            data-testid={`setup-card-adopt-${spec.name}`}
            onClick={() => onAdopt(spec)}
          >
            {adopting ? t("setup.discovery.adopting") : t("setup.card.adoptLocal")}
          </Button>
        )}
        {managedAvailable && (
          <Button
            type="button"
            size="sm"
            variant="outline"
            disabled={adoptingTool !== null}
            data-testid={`setup-card-acquire-${item.id}`}
            onClick={() => onAcquire(spec)}
          >
            {t(STRATEGY_ACTION_KEY[spec.acquire])}
          </Button>
        )}
      </div>
    );
  }
  if (!managedAvailable) return null;
  if (item.providerModule && !item.providerModule.installed) {
    const mod = item.providerModule;
    const submitting = busyModule === mod.name;
    return (
      <Button
        type="button"
        size="sm"
        variant="outline"
        disabled={submitting}
        data-testid={`setup-card-install-tool-${item.id}`}
        onClick={() => onInstallModule(mod)}
      >
        {submitting ? t("setup.catalog.installing") : t("setup.catalog.install")}
      </Button>
    );
  }
  return null;
}

export function ToolRow(props: ToolRowProps) {
  const { item } = props;
  const t = useToolSetupT();
  const restricted = item.restricted;
  const displayName = item.registryTool?.label || displayToolName(restricted?.name ?? item.id, t);

  return (
    <div
      data-testid={`setup-card-tool-${item.id}`}
      className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-line bg-surface-2 px-3 py-2 text-[13px]"
    >
      <div className="min-w-0 flex-1">
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-medium text-foreground">{displayName}</span>
          {restricted && (
            <span className="font-mono text-[11px] text-fg-muted">{restricted.version}</span>
          )}
          <ItemStatusPill status={item.status} linked={restricted?.linked ?? false} />
        </div>
        <ToolRowHint item={item} />
      </div>
      <ToolRowAction {...props} />
    </div>
  );
}

export type VendorConfirmModalProps = {
  state: VendorConfirmState;
  accepted: ReadonlySet<string>;
  busy: boolean;
  onToggle: (id: string, checked: boolean) => void;
  onConfirm: () => void;
  onClose: () => void;
};

export function VendorConfirmModal({
  state,
  accepted,
  busy,
  onToggle,
  onConfirm,
  onClose,
}: VendorConfirmModalProps) {
  const t = useToolSetupT();
  const allConfirmed = state.licenses.every((lic) => accepted.has(lic.id));

  return (
    <Dialog open onOpenChange={(next) => { if (!next && !busy) onClose(); }}>
      <DialogContent
        className="h-fit w-[min(34rem,94vw)] gap-3 p-5"
        data-testid="setup-card-vendor-dialog"
      >
        <DialogTitle>{t("setup.catalog.vendorConfirmTitle")}</DialogTitle>
        <DialogDescription className="text-[13px] text-fg-muted">
          {t("setup.catalog.vendorConfirmDesc")}
        </DialogDescription>
        <VendorLicenseChecklist
          licenses={state.licenses}
          accepted={accepted}
          disabled={busy}
          testIdPrefix="setup-card-vendor"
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
            data-testid="setup-card-vendor-confirm-submit"
            onClick={onConfirm}
          >
            {t("setup.catalog.vendorConfirmSubmit")}
          </Button>
        </div>
      </DialogContent>
    </Dialog>
  );
}

export type ContinueFooterProps = {
  disabled: boolean;
  submitted: boolean;
  onContinue: () => void;
};

export function ContinueFooter({ disabled, submitted, onContinue }: ContinueFooterProps) {
  const t = useToolSetupT();
  return (
    <div
      data-testid="setup-card-ready-bar"
      className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-success/30 bg-success/10 px-3 py-2 text-[13px]"
    >
      <div className="flex items-center gap-2 text-foreground">
        <CheckCircle2 className="size-4 shrink-0 text-success" aria-hidden />
        <span>{t("setup.card.allReadySummary")}</span>
      </div>
      <Button
        type="button"
        size="sm"
        disabled={disabled}
        data-testid="setup-card-continue"
        onClick={onContinue}
      >
        {submitted ? t("setup.card.continuing") : t("setup.card.continueAnalysis")}
      </Button>
    </div>
  );
}

export type CardPlaceholderProps = {
  loading: boolean;
  onRetry: () => void;
};

export function CardPlaceholder({ loading, onRetry }: CardPlaceholderProps) {
  const t = useToolSetupT();
  return (
    <section
      data-testid="block-tool-setup-card"
      className="space-y-2 rounded-lg border border-line bg-card p-3.5 text-[13px]"
    >
      {loading ? (
        <div className="flex items-center gap-2 text-fg-muted">
          <Loader2 className="size-4 animate-spin text-brand" aria-hidden />
          <span>{t("setup.card.loading")}</span>
        </div>
      ) : (
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-fg-muted">{t("setup.card.loadError")}</span>
          <Button type="button" size="sm" variant="outline" onClick={onRetry}>
            <RefreshCw className="mr-1.5 size-3.5" aria-hidden />
            {t("setup.card.retryLoad")}
          </Button>
        </div>
      )}
    </section>
  );
}
