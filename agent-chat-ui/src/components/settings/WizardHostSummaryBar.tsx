"use client";

import React, { useMemo, useState } from "react";
import { CheckCircle2, ChevronDown, ChevronRight, Loader2, RefreshCw } from "lucide-react";

import { Button } from "@/components/ui/button";
import { useToolSetupT } from "@/i18n/tool-setup";
import type {
  AddScanDirResponse,
  DiscoveredOpenTool,
  DiscoveredRuntime,
  RefreshDiscoveryResponse,
  RestrictedToolCatalogSpec,
  ScanCandidate,
  ScanDirRequest,
  ScanDirResponse,
  ScanDirsResponse,
  ToolsCatalog,
} from "@/lib/tool-registry/setup";
import type { AdoptRestrictedRequest, AdoptRestrictedResponse } from "@/lib/tool-registry/setup-adopt";
import { ScanDirsManager } from "./ScanDirsManager";
import { StatusPill } from "./shared";
import { describeSetupError, displayToolName } from "./tool-setup-helpers";

type WizardHostSummaryBarProps = {
  catalog: ToolsCatalog;
  pickerContainer?: Element | null;
  onScanDirectory: (req: ScanDirRequest) => Promise<ScanDirResponse>;
  onAddCustomScanDir?: (path: string) => Promise<AddScanDirResponse>;
  onRemoveCustomScanDir?: (path: string) => Promise<ScanDirsResponse>;
  onRefreshDiscovery?: () => Promise<RefreshDiscoveryResponse>;
  onAdoptRestricted?: (name: string, req: AdoptRestrictedRequest) => Promise<AdoptRestrictedResponse>;
  onOpenRestricted?: (spec: RestrictedToolCatalogSpec) => void;
};

type DetectedRestrictedEntry = {
  name: string;
  spec: RestrictedToolCatalogSpec | null;
  ready: boolean;
  path: string;
};

const isCatalogSpecReady = (spec: RestrictedToolCatalogSpec, adoptedNames: ReadonlySet<string>): boolean =>
  spec.installed || Boolean(spec.host_usable) || Boolean(spec.host_matched_path) || adoptedNames.has(spec.name);

const specPathOf = (spec: RestrictedToolCatalogSpec): string =>
  spec.binary_path || spec.host_matched_path || spec.host_mismatch_path || "";

function mergeCandidateIntoMap(
  byTool: Map<string, DetectedRestrictedEntry>,
  specByName: ReadonlyMap<string, RestrictedToolCatalogSpec>,
  cand: ScanCandidate,
  adoptedNames: ReadonlySet<string>,
): void {
  const existing = byTool.get(cand.tool);
  const isReady = cand.already_installed || cand.sha256_matched || adoptedNames.has(cand.tool);
  if (existing && (existing.ready || !isReady)) return;
  byTool.set(cand.tool, {
    name: cand.tool,
    spec: specByName.get(cand.tool) ?? null,
    ready: isReady,
    path: cand.path,
  });
}

function collectDetectedRestricted(
  catalog: ToolsCatalog,
  extraCandidates: readonly ScanCandidate[],
  adoptedNames: ReadonlySet<string>,
): DetectedRestrictedEntry[] {
  const byTool = new Map<string, DetectedRestrictedEntry>();
  const specByName = new Map(catalog.restricted.map((r) => [r.name, r]));

  for (const spec of catalog.restricted) {
    if (isCatalogSpecReady(spec, adoptedNames)) {
      byTool.set(spec.name, { name: spec.name, spec, ready: true, path: specPathOf(spec) });
    } else if (spec.host_mismatch_path) {
      byTool.set(spec.name, { name: spec.name, spec, ready: false, path: spec.host_mismatch_path });
    }
  }

  for (const cand of [...(catalog.discovery?.restricted_candidates ?? []), ...extraCandidates]) {
    mergeCandidateIntoMap(byTool, specByName, cand, adoptedNames);
  }
  return [...byTool.values()];
}

function SummaryLineText(props: {
  isScanning: boolean;
  toolCount: number;
  runtimeCount: number;
  mismatchCount: number;
}) {
  const { isScanning, toolCount, runtimeCount, mismatchCount } = props;
  const t = useToolSetupT();
  if (isScanning) {
    return (
      <span className="inline-flex items-center gap-2 text-fg-muted">
        <Loader2 className="size-3.5 shrink-0 animate-spin text-brand" aria-hidden />
        <span>{t("setup.discovery.summaryScanning")}</span>
      </span>
    );
  }
  if (toolCount > 0 || runtimeCount > 0) {
    return (
      <span className="inline-flex items-center gap-1.5 text-foreground">
        <CheckCircle2 className="size-3.5 shrink-0 text-success" aria-hidden />
        <span>{t("setup.discovery.summaryReady", { tools: toolCount, runtimes: runtimeCount })}</span>
      </span>
    );
  }
  if (mismatchCount > 0) {
    return (
      <span className="text-warning">
        {t("setup.discovery.summaryMismatchOnly", { count: mismatchCount })}
      </span>
    );
  }
  return <span className="text-fg-muted">{t("setup.discovery.summaryEmpty")}</span>;
}

function ReadyPillsSection(props: {
  runtimes: readonly DiscoveredRuntime[];
  openTools: readonly DiscoveredOpenTool[];
}) {
  const { runtimes, openTools } = props;
  const t = useToolSetupT();
  if (runtimes.length === 0 && openTools.length === 0) return null;
  return (
    <div className="space-y-1.5">
      <div className="text-[11px] font-medium text-fg-muted">{t("setup.discovery.readyHeading")}</div>
      <div className="flex flex-wrap gap-1.5">
        {runtimes.map((rt) => (
          <span
            key={`rt-${rt.id}`}
            data-testid={`discovery-runtime-${rt.id}`}
            title={rt.path ?? undefined}
            className="inline-flex items-center gap-1 rounded-md border border-line bg-card px-2 py-0.5 text-[12px] text-foreground"
          >
            <CheckCircle2 className="size-3 text-success" aria-hidden />
            <span>{displayToolName(rt.id, t)}</span>
            {rt.version && <span className="font-mono text-[11px] text-fg-muted">{rt.version}</span>}
          </span>
        ))}
        {openTools.map((tool) => (
          <span
            key={`open-${tool.tool}`}
            data-testid={`discovery-open-tool-${tool.tool}`}
            title={tool.path}
            className="inline-flex items-center gap-1 rounded-md border border-line bg-card px-2 py-0.5 text-[12px] text-foreground"
          >
            <CheckCircle2 className="size-3 text-success" aria-hidden />
            <span>{tool.label ?? displayToolName(tool.tool, t)}</span>
            {tool.version && <span className="font-mono text-[11px] text-fg-muted">{tool.version}</span>}
          </span>
        ))}
      </div>
    </div>
  );
}

function RestrictedDetectedSection(props: {
  entries: readonly DetectedRestrictedEntry[];
  managedAvailable: boolean;
  adoptingTool: string | null;
  onUseLocal?: (entry: DetectedRestrictedEntry) => void;
  onGetVerified?: (spec: RestrictedToolCatalogSpec) => void;
}) {
  const { entries, managedAvailable, adoptingTool, onUseLocal, onGetVerified } = props;
  const t = useToolSetupT();
  if (entries.length === 0) return null;
  return (
    <div className="space-y-1.5">
      <div className="text-[11px] font-medium text-fg-muted">{t("setup.discovery.restrictedHeading")}</div>
      <ul className="space-y-1.5">
        {entries.map((entry) => {
          const label = displayToolName(entry.name, t);
          if (entry.ready) {
            return (
              <li
                key={entry.name}
                data-testid={`discovery-restricted-${entry.name}`}
                className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-line bg-card px-2.5 py-1.5 text-[12px]"
              >
                <div className="min-w-0 flex-1">
                  <span className="font-medium text-foreground">{label}</span>
                  {entry.path && (
                    <div className="truncate font-mono text-[11px] text-fg-subtle" title={entry.path}>
                      {entry.path}
                    </div>
                  )}
                </div>
                <StatusPill status="host_ready" tone="ok" label={t("setup.discovery.hostReadyAutoReuse")} />
              </li>
            );
          }
          return (
            <li
              key={entry.name}
              data-testid={`discovery-restricted-${entry.name}`}
              className="space-y-1.5 rounded-lg border border-warning/30 bg-card px-2.5 py-2 text-[12px]"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="font-medium text-foreground">{label}</span>
                    <StatusPill status="mismatch" tone="warn" label={t("setup.discovery.unverifiedVersion")} />
                  </div>
                  {entry.path && (
                    <div className="mt-0.5 truncate font-mono text-[11px] text-fg-subtle" title={entry.path}>
                      {entry.path}
                    </div>
                  )}
                  <div className="mt-0.5 text-[11px] text-fg-muted">{t("setup.discovery.unverifiedNote")}</div>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {onUseLocal && entry.path && (
                    <Button
                      type="button"
                      variant="outline"
                      size="sm"
                      className="h-7 text-[12px]"
                      disabled={adoptingTool !== null}
                      data-testid={`discovery-use-local-${entry.name}`}
                      onClick={() => onUseLocal(entry)}
                    >
                      {adoptingTool === entry.name
                        ? t("setup.discovery.adopting")
                        : t("setup.discovery.useLocalVersion")}
                    </Button>
                  )}
                  {managedAvailable && entry.spec && onGetVerified && (
                    <Button
                      type="button"
                      size="sm"
                      className="h-7 text-[12px]"
                      disabled={adoptingTool !== null}
                      data-testid={`discovery-get-verified-${entry.name}`}
                      onClick={() => onGetVerified(entry.spec!)}
                    >
                      {entry.spec.version
                        ? t("setup.discovery.getVerifiedVersionNum", { version: entry.spec.version })
                        : t("setup.discovery.getVerifiedVersion")}
                    </Button>
                  )}
                </div>
              </div>
            </li>
          );
        })}
      </ul>
    </div>
  );
}

function HostDiscoveryDrawer(props: {
  readyRuntimes: readonly DiscoveredRuntime[];
  openTools: readonly DiscoveredOpenTool[];
  detectedRestricted: readonly DetectedRestrictedEntry[];
  managedAvailable: boolean;
  defaultDirs: readonly string[];
  customDirs: readonly string[];
  pickerContainer?: Element | null;
  isScanning: boolean;
  showRefresh: boolean;
  adoptingTool: string | null;
  scanWarning: "timedOut" | "truncated" | null;
  error: string | null;
  notice: string | null;
  onRefresh: () => void;
  onUseLocal?: (entry: DetectedRestrictedEntry) => void;
  onGetVerified?: (spec: RestrictedToolCatalogSpec) => void;
  onAddDir: (path: string) => Promise<AddScanDirResponse>;
  onRemoveDir: (path: string) => Promise<ScanDirsResponse>;
}) {
  const {
    readyRuntimes, openTools, detectedRestricted, managedAvailable, defaultDirs, customDirs,
    pickerContainer, isScanning, showRefresh, adoptingTool, scanWarning, error, notice,
    onRefresh, onUseLocal, onGetVerified, onAddDir, onRemoveDir,
  } = props;
  const t = useToolSetupT();
  return (
    <div data-testid="host-discovery-drawer" className="mt-2.5 space-y-3 border-t border-line pt-2.5">
      {showRefresh && (
        <div className="flex justify-end">
          <Button
            type="button"
            variant="outline"
            size="sm"
            className="h-7 text-[12px]"
            disabled={isScanning}
            data-testid="discovery-refresh-btn"
            onClick={onRefresh}
          >
            <RefreshCw className={`mr-1 size-3 ${isScanning ? "animate-spin" : ""}`} aria-hidden />
            {t("setup.discovery.refresh")}
          </Button>
        </div>
      )}
      <ReadyPillsSection runtimes={readyRuntimes} openTools={openTools} />
      <RestrictedDetectedSection
        entries={detectedRestricted}
        managedAvailable={managedAvailable}
        adoptingTool={adoptingTool}
        onUseLocal={onUseLocal}
        onGetVerified={onGetVerified}
      />
      {scanWarning && (
        <div data-testid="discovery-scan-warning" className="rounded-md border border-warning/30 bg-warning/10 px-2.5 py-1.5 text-[12px] text-warning">
          {scanWarning === "timedOut" ? t("setup.scan.timedOut") : t("setup.scan.truncated")}
        </div>
      )}
      {error && <div role="alert" data-testid="discovery-error" className="text-[12px] text-destructive">{error}</div>}
      {notice && <div role="status" data-testid="discovery-notice" className="text-[12px] text-success">{notice}</div>}
      <ScanDirsManager
        defaultDirs={defaultDirs}
        customDirs={customDirs}
        pickerContainer={pickerContainer}
        disabled={adoptingTool !== null}
        onAddDir={onAddDir}
        onRemoveDir={onRemoveDir}
      />
    </div>
  );
}

const scanWarningFrom = (scan: ScanDirResponse): "timedOut" | "truncated" | null => {
  if (scan.timed_out) return "timedOut";
  if (scan.truncated) return "truncated";
  return null;
};

export function WizardHostSummaryBar(props: WizardHostSummaryBarProps) {
  const {
    catalog, pickerContainer, onScanDirectory, onAddCustomScanDir, onRemoveCustomScanDir,
    onRefreshDiscovery, onAdoptRestricted, onOpenRestricted,
  } = props;
  const t = useToolSetupT();
  const discovery = catalog.discovery;
  const [expanded, setExpanded] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [extraCandidates, setExtraCandidates] = useState<ScanCandidate[]>([]);
  const [localCustomDirs, setLocalCustomDirs] = useState<string[]>([]);
  const [adoptedNames, setAdoptedNames] = useState<Set<string>>(() => new Set());
  const [adoptingTool, setAdoptingTool] = useState<string | null>(null);
  const [scanWarning, setScanWarning] = useState<"timedOut" | "truncated" | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const readyRuntimes = useMemo(() => (discovery?.runtimes ?? []).filter((rt) => rt.ready), [discovery?.runtimes]);
  const openTools = useMemo(() => discovery?.open_tools ?? [], [discovery?.open_tools]);
  const detectedRestricted = useMemo(
    () => collectDetectedRestricted(catalog, extraCandidates, adoptedNames),
    [catalog, extraCandidates, adoptedNames],
  );
  const readyRestrictedCount = detectedRestricted.filter((e) => e.ready).length;
  const isScanning = discovery?.status === "scanning" || refreshing;
  const customDirs = onAddCustomScanDir ? (discovery?.custom_dirs ?? []) : localCustomDirs;

  const handleRefresh = async () => {
    if (!onRefreshDiscovery || isScanning) return;
    setRefreshing(true);
    setError(null);
    setScanWarning(null);
    try {
      await onRefreshDiscovery();
      setExtraCandidates([]);
    } catch (err) {
      setError(describeSetupError(err, t).message);
    } finally {
      setRefreshing(false);
    }
  };

  const handleAddDir = async (path: string): Promise<AddScanDirResponse> => {
    setError(null);
    if (onAddCustomScanDir) {
      const res = await onAddCustomScanDir(path);
      setScanWarning(scanWarningFrom(res.scan));
      if (res.scan.candidates.length > 0) setExtraCandidates((prev) => [...prev, ...res.scan.candidates]);
      return res;
    }
    const scan = await onScanDirectory({ path });
    setScanWarning(scanWarningFrom(scan));
    if (scan.candidates.length > 0) setExtraCandidates((prev) => [...prev, ...scan.candidates]);
    const nextDirs = localCustomDirs.includes(path) ? localCustomDirs : [...localCustomDirs, path];
    setLocalCustomDirs(nextDirs);
    return { default_dirs: discovery?.default_dirs ?? [], custom_dirs: nextDirs, scan };
  };

  const handleRemoveDir = async (path: string): Promise<ScanDirsResponse> => {
    setScanWarning(null);
    const prefix = path.endsWith("/") ? path : `${path}/`;
    setExtraCandidates((prev) => prev.filter((c) => c.path !== path && !c.path.startsWith(prefix)));
    if (onRemoveCustomScanDir) return onRemoveCustomScanDir(path);
    const next = localCustomDirs.filter((item) => item !== path);
    setLocalCustomDirs(next);
    return { default_dirs: discovery?.default_dirs ?? [], custom_dirs: next };
  };

  const handleUseLocal = async (entry: DetectedRestrictedEntry) => {
    if (!onAdoptRestricted || !entry.path || adoptingTool !== null) return;
    setAdoptingTool(entry.name);
    setError(null);
    setNotice(null);
    try {
      await onAdoptRestricted(entry.name, { path: entry.path, allow_unverified_version: true });
      setAdoptedNames((prev) => new Set(prev).add(entry.name));
      setNotice(t("setup.discovery.adoptedNotice", { tool: displayToolName(entry.name, t) }));
    } catch (err) {
      setError(describeSetupError(err, t).message);
    } finally {
      setAdoptingTool(null);
    }
  };

  return (
    <div data-testid="host-discovery-summary" className="rounded-xl border border-line bg-surface-2 px-3 py-2">
      <div className="flex flex-wrap items-center justify-between gap-2 text-[12px]">
        <SummaryLineText
          isScanning={isScanning}
          toolCount={openTools.length + readyRestrictedCount}
          runtimeCount={readyRuntimes.length}
          mismatchCount={detectedRestricted.length - readyRestrictedCount}
        />
        <Button
          type="button"
          variant="ghost"
          size="sm"
          className="h-7 px-2 text-[12px] text-brand"
          aria-expanded={expanded}
          data-testid="host-discovery-toggle"
          onClick={() => setExpanded((prev) => !prev)}
        >
          {expanded ? t("setup.discovery.hideDetails") : t("setup.discovery.toggleDetails")}
          {expanded ? <ChevronDown className="ml-1 size-3.5" aria-hidden /> : <ChevronRight className="ml-1 size-3.5" aria-hidden />}
        </Button>
      </div>
      {expanded && (
        <HostDiscoveryDrawer
          readyRuntimes={readyRuntimes}
          openTools={openTools}
          detectedRestricted={detectedRestricted}
          managedAvailable={catalog.managed_install_available}
          defaultDirs={discovery?.default_dirs ?? []}
          customDirs={customDirs}
          pickerContainer={pickerContainer}
          isScanning={isScanning}
          showRefresh={Boolean(onRefreshDiscovery)}
          adoptingTool={adoptingTool}
          scanWarning={scanWarning}
          error={error}
          notice={notice}
          onRefresh={() => void handleRefresh()}
          onUseLocal={onAdoptRestricted ? (entry) => void handleUseLocal(entry) : undefined}
          onGetVerified={onOpenRestricted}
          onAddDir={handleAddDir}
          onRemoveDir={handleRemoveDir}
        />
      )}
    </div>
  );
}
