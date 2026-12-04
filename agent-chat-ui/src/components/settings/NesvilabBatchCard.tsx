"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { ExternalLink } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { useToolSetupT } from "@/i18n/tool-setup";
import {
  collectVendorLicenses,
  isSafeHttpUrl,
  waitForToolTaskTerminal,
  type AcademicProfile,
  type CatalogModuleSpec,
  type RequestCodeResponse,
  type RestrictedAcquireRequest,
  type RestrictedToolCatalogSpec,
  type ToolTaskSnapshot,
} from "@/lib/tool-registry/setup";
import type {
  AdoptRestrictedRequest,
  AdoptRestrictedResponse,
  BatchNesvilabCodesRequest,
  BatchNesvilabCodesResponse,
  BatchNesvilabToolResult,
} from "@/lib/tool-registry/setup-adopt";
import { cn } from "@/lib/utils";
import { VendorLicenseChecklist } from "./VendorLicenseChecklist";
import {
  EMPTY_PROFILE,
  buildAcceptedAgreementsMap,
  deduplicateAgreements,
  isProfileFilled,
  mergeUntouchedProfile,
  runSequentialNesvilabDownloads,
  toggleStringSet,
  trimProfile,
  type DeduplicatedAgreement,
  type ProfileField,
  type ToolDownloadState,
} from "./nesvilab-batch-helpers";
import { StatusPill } from "./shared";
import { describeSetupError, displayToolName } from "./tool-setup-helpers";

type NesvilabBatchCardProps = {
  tools: readonly RestrictedToolCatalogSpec[];
  modules: readonly CatalogModuleSpec[];
  academicProfile: AcademicProfile | null;
  onRequestBatchCodes: (req: BatchNesvilabCodesRequest) => Promise<BatchNesvilabCodesResponse>;
  onAcquireRestricted: (
    name: string,
    req: RestrictedAcquireRequest,
  ) => Promise<ToolTaskSnapshot | RequestCodeResponse>;
  onAdoptRestricted?: (name: string, req: AdoptRestrictedRequest) => Promise<AdoptRestrictedResponse>;
  waitForTask?: (taskId: string, signal?: AbortSignal) => Promise<ToolTaskSnapshot>;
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
              <span data-testid={`nesvilab-mismatch-status-${tool.name}`}>
                <StatusPill status="mismatch" tone="warn" label={t("setup.discovery.unverifiedVersion")} />
              </span>
            </div>
            <div
              data-testid={`nesvilab-mismatch-path-${tool.name}`}
              className="mt-0.5 truncate font-mono text-[11px] text-fg-subtle"
              title={tool.host_mismatch_path ?? undefined}
            >
              {tool.host_mismatch_path}
            </div>
            <div data-testid={`nesvilab-mismatch-note-${tool.name}`} className="mt-0.5 text-[11px] text-fg-muted">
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
      <div className="text-[12px] font-medium text-fg-muted">{t("setup.nesvilabBatch.toolsLabel")}</div>
      <div className="flex flex-wrap gap-2">
        {tools.map((tool) => {
          const checked = selected.has(tool.name);
          return (
            <label
              key={tool.name}
              data-testid={`nesvilab-batch-tool-${tool.name}`}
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

function ProfileFieldsGrid(props: {
  profile: AcademicProfile;
  saveProfile: boolean;
  busy: boolean;
  onChange: (patch: Partial<AcademicProfile>) => void;
  onSaveProfileChange: (checked: boolean) => void;
}) {
  const { profile, saveProfile, busy, onChange, onSaveProfileChange } = props;
  const t = useToolSetupT();
  return (
    <div className="space-y-2">
      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
        <label className="flex flex-col gap-1 text-[12px]">
          <span>{t("setup.restricted.nesvilab.firstName")}</span>
          <Input
            data-testid="nesvilab-batch-first-name"
            value={profile.first_name}
            disabled={busy}
            onChange={(e) => onChange({ first_name: e.target.value })}
            className="h-8 bg-background text-[13px]"
          />
        </label>
        <label className="flex flex-col gap-1 text-[12px]">
          <span>{t("setup.restricted.nesvilab.lastName")}</span>
          <Input
            data-testid="nesvilab-batch-last-name"
            value={profile.last_name}
            disabled={busy}
            onChange={(e) => onChange({ last_name: e.target.value })}
            className="h-8 bg-background text-[13px]"
          />
        </label>
        <label className="flex flex-col gap-1 text-[12px]">
          <span>{t("setup.restricted.nesvilab.email")}</span>
          <Input
            type="email"
            data-testid="nesvilab-batch-email"
            value={profile.email}
            disabled={busy}
            onChange={(e) => onChange({ email: e.target.value })}
            className="h-8 bg-background text-[13px]"
          />
        </label>
        <label className="flex flex-col gap-1 text-[12px]">
          <span>{t("setup.restricted.nesvilab.institution")}</span>
          <Input
            data-testid="nesvilab-batch-institution"
            value={profile.institution}
            disabled={busy}
            onChange={(e) => onChange({ institution: e.target.value })}
            className="h-8 bg-background text-[13px]"
          />
        </label>
      </div>
      <label className="flex items-center gap-2 text-[12px] text-fg-muted">
        <input
          type="checkbox"
          data-testid="nesvilab-batch-save-profile"
          checked={saveProfile}
          disabled={busy}
          onChange={(e) => onSaveProfileChange(e.target.checked)}
        />
        {t("setup.restricted.nesvilab.saveProfile")}
      </label>
    </div>
  );
}

function BatchAgreementsList(props: {
  agreements: readonly DeduplicatedAgreement[];
  accepted: ReadonlySet<string>;
  busy: boolean;
  onToggle: (key: string, checked: boolean) => void;
}) {
  const { agreements, accepted, busy, onToggle } = props;
  const t = useToolSetupT();
  if (agreements.length === 0) return null;
  return (
    <div
      data-testid="nesvilab-batch-agreements"
      className="space-y-1.5 rounded-lg border border-line bg-surface-2 p-2.5"
    >
      <div className="text-[12px] font-medium text-foreground">
        {t("setup.restricted.nesvilab.agreementsTitle")}
      </div>
      {agreements.map((ag) => (
        <label key={ag.key} className="flex items-start gap-2 text-[12px]">
          <input
            type="checkbox"
            className="mt-0.5"
            data-testid={`nesvilab-batch-agreement-${ag.testId}`}
            checked={accepted.has(ag.key)}
            disabled={busy}
            onChange={(e) => onToggle(ag.key, e.target.checked)}
          />
          <span className="flex flex-wrap items-center gap-x-2">
            <span>{ag.label}</span>
            {isSafeHttpUrl(ag.url) && (
              <a
                href={ag.url}
                target="_blank"
                rel="noreferrer noopener"
                className="inline-flex items-center gap-0.5 text-brand underline"
              >
                {t("setup.restricted.nesvilab.viewPdf")}
                <ExternalLink className="size-3" aria-hidden />
              </a>
            )}
          </span>
        </label>
      ))}
    </div>
  );
}

function DownloadStatusLabel({ state }: { state?: ToolDownloadState }) {
  const t = useToolSetupT();
  if (!state || state.status === "idle") return null;
  if (state.status === "downloading") {
    return <span className="text-[11px] text-brand">{t("setup.nesvilabBatch.statusDownloading")}</span>;
  }
  if (state.status === "completed") {
    return <span className="text-[11px] text-success">{t("setup.nesvilabBatch.statusCompleted")}</span>;
  }
  if (state.status === "cancelled") {
    return <span className="text-[11px] text-warning">{t("setup.nesvilabBatch.statusCancelled")}</span>;
  }
  return (
    <span className="text-[11px] text-destructive">
      {t("setup.nesvilabBatch.statusFailed", { detail: state.detail ?? "" })}
    </span>
  );
}

function BatchCodesSection(props: {
  sentEmail: string;
  results: readonly BatchNesvilabToolResult[];
  codes: Readonly<Record<string, string>>;
  downloadStates: Readonly<Record<string, ToolDownloadState>>;
  downloading: boolean;
  canDownload: boolean;
  onCodeChange: (tool: string, value: string) => void;
  onDownloadAll: () => void;
}) {
  const {
    sentEmail, results, codes, downloadStates, downloading, canDownload,
    onCodeChange, onDownloadAll,
  } = props;
  const t = useToolSetupT();
  const hasSucceeded = results.some((r) => r.ok);
  return (
    <div data-testid="nesvilab-batch-codes-section" className="space-y-2 rounded-lg border border-line bg-surface-2 p-2.5">
      {hasSucceeded && (
        <div className="text-[12px] text-fg-muted">
          {t("setup.nesvilabBatch.codesSentSummary", { email: sentEmail })}
        </div>
      )}
      <div className="space-y-2">
        {results.map((row) => {
          const label = displayToolName(row.tool, t);
          if (!row.ok) {
            return (
              <div
                key={row.tool}
                data-testid={`nesvilab-batch-code-error-${row.tool}`}
                className="rounded-md border border-destructive/30 bg-destructive/10 px-2.5 py-1.5 text-[12px] text-destructive"
              >
                <span className="font-medium">{label}: </span>
                <span>{row.message}</span>
              </div>
            );
          }
          return (
            <div key={row.tool} className="flex flex-wrap items-center gap-2">
              <span className="w-24 shrink-0 text-[12px] font-medium text-foreground">{label}</span>
              <Input
                data-testid={`nesvilab-batch-code-${row.tool}`}
                value={codes[row.tool] ?? ""}
                disabled={downloading}
                placeholder={t("setup.nesvilabBatch.codePlaceholder", { tool: label })}
                onChange={(e) => onCodeChange(row.tool, e.target.value)}
                className="h-7 min-w-[160px] flex-1 bg-background font-mono text-[12px]"
              />
              <DownloadStatusLabel state={downloadStates[row.tool]} />
            </div>
          );
        })}
      </div>
      {hasSucceeded && (
        <div className="flex justify-end pt-1">
          <Button
            type="button"
            size="sm"
            disabled={!canDownload}
            data-testid="nesvilab-batch-download-all"
            onClick={onDownloadAll}
          >
            {downloading ? t("setup.nesvilabBatch.downloadingAll") : t("setup.nesvilabBatch.downloadAll")}
          </Button>
        </div>
      )}
    </div>
  );
}

function useNesvilabBatchController(props: NesvilabBatchCardProps) {
  const {
    tools, modules, academicProfile, onRequestBatchCodes, onAcquireRestricted,
    onAdoptRestricted, waitForTask = (id, signal) => waitForToolTaskTerminal(id, 500, 600_000, signal),
    onBusyChange,
  } = props;
  const t = useToolSetupT();
  const [deselected, setDeselected] = useState<Set<string>>(() => new Set());
  const [profile, setProfile] = useState<AcademicProfile>(academicProfile ?? EMPTY_PROFILE);
  const [saveProfile, setSaveProfile] = useState(true);
  const [acceptedKeys, setAcceptedKeys] = useState<Set<string>>(() => new Set());
  const [acceptedVendors, setAcceptedVendors] = useState<Set<string>>(() => new Set());
  const [sending, setSending] = useState(false);
  const [downloading, setDownloading] = useState(false);
  const [adoptingTool, setAdoptingTool] = useState<string | null>(null);
  const [sentEmail, setSentEmail] = useState("");
  const [codeResults, setCodeResults] = useState<BatchNesvilabToolResult[] | null>(null);
  const [codes, setCodes] = useState<Record<string, string>>({});
  const [downloadStates, setDownloadStates] = useState<Record<string, ToolDownloadState>>({});
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const touchedRef = useRef<Set<ProfileField>>(new Set());
  const onBusyChangeRef = useRef(onBusyChange);
  onBusyChangeRef.current = onBusyChange;

  useEffect(() => {
    if (!academicProfile) return;
    setProfile((prev) => mergeUntouchedProfile(prev, academicProfile, touchedRef.current));
  }, [academicProfile]);

  useEffect(() => () => {
    abortRef.current?.abort();
    onBusyChangeRef.current?.(false);
  }, []);

  const selectedTools = useMemo(() => tools.filter((tool) => !deselected.has(tool.name)), [tools, deselected]);
  const selectedNames = useMemo(() => new Set(selectedTools.map((tool) => tool.name)), [selectedTools]);
  const agreements = useMemo(() => deduplicateAgreements(selectedTools), [selectedTools]);
  const vendorLicenses = useMemo(
    () => collectVendorLicenses(modules, selectedTools.flatMap((tool) => tool.requires)),
    [modules, selectedTools],
  );

  const allAgreementsAccepted = agreements.every((ag) => acceptedKeys.has(ag.key));
  const allVendorsAccepted = vendorLicenses.every((v) => acceptedVendors.has(v.id));
  const busy = sending || downloading || adoptingTool !== null;
  const canSend = !busy && selectedTools.length > 0 && isProfileFilled(profile) && allAgreementsAccepted;

  const downloadableTools = useMemo(() => {
    const okNames = new Set((codeResults ?? []).filter((r) => r.ok).map((r) => r.tool));
    return selectedTools.filter(
      (tool) =>
        okNames.has(tool.name) &&
        downloadStates[tool.name]?.status !== "completed" &&
        (codes[tool.name] ?? "").trim().length > 0,
    );
  }, [codeResults, selectedTools, codes, downloadStates]);
  const canDownload = !busy && downloadableTools.length > 0 && allAgreementsAccepted && allVendorsAccepted;

  const setProfilePatch = (patch: Partial<AcademicProfile>) => {
    for (const key of Object.keys(patch) as ProfileField[]) touchedRef.current.add(key);
    setProfile((prev) => ({ ...prev, ...patch }));
  };

  const handleRequestCodes = async () => {
    if (!canSend) return;
    setSending(true);
    setError(null);
    onBusyChange?.(true);
    try {
      const res = await onRequestBatchCodes({
        tools: selectedTools.map((tool) => tool.name),
        profile: trimProfile(profile),
        accepted_agreements: buildAcceptedAgreementsMap(selectedTools, acceptedKeys),
        save_profile: saveProfile,
      });
      setSentEmail(res.email || profile.email.trim());
      setCodeResults(res.results);
    } catch (err) {
      setError(describeSetupError(err, t).message);
    } finally {
      setSending(false);
      onBusyChangeRef.current?.(false);
    }
  };

  const handleDownloadAll = async () => {
    if (!canDownload) return;
    const ctl = new AbortController();
    abortRef.current = ctl;
    setDownloading(true);
    setError(null);
    onBusyChange?.(true);
    try {
      await runSequentialNesvilabDownloads({
        tools: downloadableTools,
        codes,
        agreementsByTool: buildAcceptedAgreementsMap(downloadableTools, acceptedKeys),
        modules,
        acceptedVendors,
        signal: ctl.signal,
        t,
        onStatus: (toolName, nextState) => setDownloadStates((prev) => ({ ...prev, [toolName]: nextState })),
        onAcquire: onAcquireRestricted,
        waitTask: waitForTask,
      });
    } finally {
      if (abortRef.current === ctl) abortRef.current = null;
      if (!ctl.signal.aborted) setDownloading(false);
      onBusyChangeRef.current?.(false);
    }
  };

  const handleUseLocal = async (tool: RestrictedToolCatalogSpec) => {
    if (!onAdoptRestricted || !tool.host_mismatch_path || busy) return;
    setAdoptingTool(tool.name);
    setError(null);
    onBusyChange?.(true);
    try {
      await onAdoptRestricted(tool.name, { path: tool.host_mismatch_path, allow_unverified_version: true });
    } catch (err) {
      setError(describeSetupError(err, t).message);
    } finally {
      setAdoptingTool(null);
      onBusyChangeRef.current?.(false);
    }
  };

  return {
    selectedNames, agreements, vendorLicenses, profile, saveProfile, acceptedKeys, acceptedVendors,
    sending, downloading, adoptingTool, sentEmail, codeResults, codes, downloadStates, error,
    busy, canSend, canDownload, setSaveProfile, setProfilePatch,
    toggleTool: (name: string, checked: boolean) => setDeselected((prev) => toggleStringSet(prev, name, !checked)),
    toggleAgreement: (key: string, checked: boolean) => setAcceptedKeys((prev) => toggleStringSet(prev, key, checked)),
    toggleVendor: (id: string, checked: boolean) => setAcceptedVendors((prev) => toggleStringSet(prev, id, checked)),
    setToolCode: (tool: string, value: string) => setCodes((prev) => ({ ...prev, [tool]: value })),
    handleRequestCodes, handleDownloadAll, handleUseLocal,
  };
}

export function NesvilabBatchCard(props: NesvilabBatchCardProps) {
  const t = useToolSetupT();
  const ctrl = useNesvilabBatchController(props);
  if (props.tools.length === 0) return null;

  return (
    <div data-testid="nesvilab-batch-card" className="space-y-3 rounded-xl border border-line bg-card p-3.5">
      <div className="space-y-0.5">
        <div className="text-[13px] font-semibold text-foreground">{t("setup.nesvilabBatch.title")}</div>
        <div className="text-[12px] text-fg-muted">{t("setup.nesvilabBatch.desc")}</div>
      </div>

      <MismatchBannerList
        tools={props.tools}
        busy={ctrl.busy}
        adoptingTool={ctrl.adoptingTool}
        onUseLocal={props.onAdoptRestricted ? (tool) => void ctrl.handleUseLocal(tool) : undefined}
      />

      <ToolSelectorRow
        tools={props.tools}
        selected={ctrl.selectedNames}
        busy={ctrl.busy}
        onToggle={ctrl.toggleTool}
      />

      <ProfileFieldsGrid
        profile={ctrl.profile}
        saveProfile={ctrl.saveProfile}
        busy={ctrl.busy}
        onChange={ctrl.setProfilePatch}
        onSaveProfileChange={ctrl.setSaveProfile}
      />

      <BatchAgreementsList
        agreements={ctrl.agreements}
        accepted={ctrl.acceptedKeys}
        busy={ctrl.busy}
        onToggle={ctrl.toggleAgreement}
      />

      <VendorLicenseChecklist
        licenses={ctrl.vendorLicenses}
        accepted={ctrl.acceptedVendors}
        disabled={ctrl.busy}
        testIdPrefix="nesvilab-batch-vendor"
        heading={t("setup.restricted.vendorRequired")}
        onToggle={ctrl.toggleVendor}
      />

      <div className="flex justify-end">
        <Button
          type="button"
          size="sm"
          disabled={!ctrl.canSend}
          data-testid="nesvilab-batch-request-codes"
          onClick={() => void ctrl.handleRequestCodes()}
        >
          {ctrl.sending ? t("setup.nesvilabBatch.sendingCodes") : t("setup.nesvilabBatch.sendAllCodes")}
        </Button>
      </div>

      {ctrl.codeResults && (
        <BatchCodesSection
          sentEmail={ctrl.sentEmail}
          results={ctrl.codeResults}
          codes={ctrl.codes}
          downloadStates={ctrl.downloadStates}
          downloading={ctrl.downloading}
          canDownload={ctrl.canDownload}
          onCodeChange={ctrl.setToolCode}
          onDownloadAll={() => void ctrl.handleDownloadAll()}
        />
      )}

      {ctrl.error && (
        <div role="alert" data-testid="nesvilab-batch-error" className="text-[12px] text-destructive">
          {ctrl.error}
        </div>
      )}
    </div>
  );
}
