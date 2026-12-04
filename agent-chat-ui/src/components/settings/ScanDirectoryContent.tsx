"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";

import { FileTreeBrowser } from "@/components/thread/file-tree-browser";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { useEscapeClose } from "@/hooks/use-escape-close";
import { useToolSetupT } from "@/i18n/tool-setup";
import type {
  ScanCandidate,
  ScanDirRequest,
  ScanDirResponse,
} from "@/lib/tool-registry/setup";
import type { AdoptRestrictedRequest, AdoptRestrictedResponse } from "@/lib/tool-registry/setup-adopt";
import { ScanAdoptBar, ScanCandidateRow } from "./ScanCandidateList";
import { adoptCandidatesSerially, candidateStateOf, updateStringSet } from "./scan-bind-helpers";
import { describeSetupError, displayToolName } from "./tool-setup-helpers";

type ScanDirectoryContentProps = {
  pickerContainer?: Element | null;
  externalResult?: ScanDirResponse | null;
  onScan: (req: ScanDirRequest) => Promise<ScanDirResponse>;
  onAdopt: (name: string, req: AdoptRestrictedRequest) => Promise<AdoptRestrictedResponse>;
  onBusyChange?: (busy: boolean) => void;
};

function ScanPathInputRow(props: {
  dirPath: string;
  scanning: boolean;
  adopting: boolean;
  onChangePath: (value: string) => void;
  onBrowse: () => void;
  onScan: () => void;
}) {
  const { dirPath, scanning, adopting, onChangePath, onBrowse, onScan } = props;
  const t = useToolSetupT();
  const busy = scanning || adopting;
  return (
    <div className="space-y-1">
      <div className="text-[12px] text-foreground">{t("setup.scan.pathLabel")}</div>
      <div className="flex flex-wrap gap-2">
        <Input
          data-testid="scan-dir-input"
          value={dirPath}
          disabled={busy}
          placeholder={t("setup.scan.pathPlaceholder")}
          onChange={(e) => onChangePath(e.target.value)}
          className="h-8 min-w-[200px] flex-1 bg-background font-mono text-[12px]"
        />
        <Button type="button" variant="outline" size="sm" disabled={busy} data-testid="scan-dir-browse" onClick={onBrowse}>
          {t("setup.scan.browse")}
        </Button>
        <Button type="button" size="sm" disabled={busy || !dirPath.trim()} data-testid="scan-dir-submit" onClick={onScan}>
          {scanning ? t("setup.scan.scanning") : t("setup.scan.submit")}
        </Button>
      </div>
    </div>
  );
}

function ScanResultsSection(props: {
  result: ScanDirResponse;
  adoptedPaths: ReadonlySet<string>;
  selectedPaths: ReadonlySet<string>;
  selectedMatchedCount: number;
  hasMatchedCandidates: boolean;
  adopting: boolean;
  adoptingPath: string | null;
  onToggleCandidate: (path: string, checked: boolean) => void;
  onUseLocal: (candidate: ScanCandidate) => void;
  onAdoptSelected: () => void;
}) {
  const {
    result, adoptedPaths, selectedPaths, selectedMatchedCount, hasMatchedCandidates,
    adopting, adoptingPath, onToggleCandidate, onUseLocal, onAdoptSelected,
  } = props;
  const t = useToolSetupT();
  return (
    <div data-testid="scan-results" className="space-y-3">
      {result.timed_out && (
        <div className="rounded-lg border border-warning/30 bg-warning/10 px-3 py-2 text-[12px] text-warning">
          {t("setup.scan.timedOut")}
        </div>
      )}
      {!result.timed_out && result.truncated && (
        <div className="rounded-lg border border-warning/30 bg-warning/10 px-3 py-2 text-[12px] text-warning">
          {t("setup.scan.truncated")}
        </div>
      )}
      {result.candidates.length === 0 ? (
        <p className="text-[13px] text-fg-muted">{t("setup.scan.empty")}</p>
      ) : (
        <>
          <ul className="max-h-56 space-y-1.5 overflow-y-auto pr-1">
            {result.candidates.map((cand) => (
              <ScanCandidateRow
                key={cand.path}
                candidate={cand}
                adoptedPaths={adoptedPaths}
                selected={selectedPaths.has(cand.path)}
                disabled={adopting}
                adoptingPath={adoptingPath}
                onToggle={onToggleCandidate}
                onUseLocal={onUseLocal}
              />
            ))}
          </ul>
          {hasMatchedCandidates && (
            <ScanAdoptBar
              selectedCount={selectedMatchedCount}
              adopting={adopting}
              onAdoptSelected={onAdoptSelected}
            />
          )}
        </>
      )}
    </div>
  );
}

const addPaths = (prev: ReadonlySet<string>, items: readonly ScanCandidate[]): Set<string> => {
  const next = new Set(prev);
  for (const item of items) next.add(item.path);
  return next;
};

const removePaths = (prev: ReadonlySet<string>, items: readonly ScanCandidate[]): Set<string> => {
  const next = new Set(prev);
  for (const item of items) next.delete(item.path);
  return next;
};

function useScanDirectoryController(props: Pick<ScanDirectoryContentProps, "externalResult" | "onScan" | "onAdopt" | "onBusyChange">) {
  const { externalResult = null, onScan, onAdopt, onBusyChange } = props;
  const t = useToolSetupT();
  const [dirPath, setDirPath] = useState("");
  const [scanning, setScanning] = useState(false);
  const [adopting, setAdopting] = useState(false);
  const [adoptingPath, setAdoptingPath] = useState<string | null>(null);
  const [result, setResult] = useState<ScanDirResponse | null>(null);
  const [selectedPaths, setSelectedPaths] = useState<Set<string>>(() => new Set());
  const [adoptedPaths, setAdoptedPaths] = useState<Set<string>>(() => new Set());
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const prevExternalRef = useRef<ScanDirResponse | null>(null);
  const onBusyChangeRef = useRef(onBusyChange);
  onBusyChangeRef.current = onBusyChange;

  useEffect(() => () => {
    abortRef.current?.abort();
    onBusyChangeRef.current?.(false);
  }, []);

  const applyScanResult = (next: ScanDirResponse) => {
    setResult(next);
    setAdoptedPaths(new Set());
    setSelectedPaths(new Set(next.candidates.filter((c) => candidateStateOf(c) === "matched").map((c) => c.path)));
  };

  useEffect(() => {
    if (externalResult) {
      applyScanResult(externalResult);
    } else if (prevExternalRef.current !== null) {
      setResult(null);
      setSelectedPaths(new Set());
      setAdoptedPaths(new Set());
      setError(null);
      setNotice(null);
    }
    prevExternalRef.current = externalResult;
  }, [externalResult]);

  const matchedCandidates = useMemo(
    () => (result?.candidates ?? []).filter((c) => candidateStateOf(c, adoptedPaths) === "matched"),
    [result, adoptedPaths],
  );
  const selectedCandidates = useMemo(
    () => matchedCandidates.filter((c) => selectedPaths.has(c.path)),
    [matchedCandidates, selectedPaths],
  );

  const handleScan = async () => {
    if (scanning || adopting || !dirPath.trim()) return;
    setScanning(true);
    setError(null);
    setNotice(null);
    try {
      applyScanResult(await onScan({ path: dirPath.trim() }));
    } catch (err) {
      setError(describeSetupError(err, t).message);
    } finally {
      setScanning(false);
    }
  };

  const handleAdoptSelected = async () => {
    if (adopting || adoptingPath !== null || selectedCandidates.length === 0) return;
    const ctl = new AbortController();
    abortRef.current = ctl;
    setAdopting(true);
    onBusyChange?.(true);
    setError(null);
    setNotice(null);
    try {
      const { succeeded, failures } = await adoptCandidatesSerially({
        candidates: selectedCandidates, signal: ctl.signal, t, onAdopt,
      });
      if (ctl.signal.aborted) return;
      if (succeeded.length > 0) {
        setAdoptedPaths((prev) => addPaths(prev, succeeded));
        setSelectedPaths((prev) => removePaths(prev, succeeded));
        setNotice(t("setup.scan.adoptedSuccess", { count: succeeded.length }));
      }
      if (failures.length > 0) setError(t("setup.scan.adoptFailedSummary", { details: failures.join("; ") }));
    } finally {
      if (abortRef.current === ctl) abortRef.current = null;
      if (!ctl.signal.aborted) {
        setAdopting(false);
        onBusyChange?.(false);
      }
    }
  };

  const handleUseLocal = async (candidate: ScanCandidate) => {
    if (adopting || adoptingPath !== null) return;
    setAdoptingPath(candidate.path);
    onBusyChange?.(true);
    setError(null);
    setNotice(null);
    try {
      await onAdopt(candidate.tool, { path: candidate.path, allow_unverified_version: true });
      setAdoptedPaths((prev) => new Set(prev).add(candidate.path));
      setNotice(t("setup.discovery.adoptedNotice", { tool: displayToolName(candidate.tool, t) }));
    } catch (err) {
      setError(describeSetupError(err, t).message);
    } finally {
      setAdoptingPath(null);
      onBusyChange?.(false);
    }
  };

  return {
    dirPath, setDirPath, scanning, adopting, adoptingPath, result, adoptedPaths, selectedPaths,
    matchedCount: matchedCandidates.length, selectedCount: selectedCandidates.length,
    error, notice,
    toggleCandidate: (path: string, checked: boolean) => setSelectedPaths((prev) => updateStringSet(prev, path, checked)),
    handleScan, handleAdoptSelected, handleUseLocal,
  };
}

export function ScanDirectoryContent(props: ScanDirectoryContentProps) {
  const { pickerContainer, externalResult, onScan, onAdopt, onBusyChange } = props;
  const [browsing, setBrowsing] = useState(false);
  const ctrl = useScanDirectoryController({ externalResult, onScan, onAdopt, onBusyChange });
  useEscapeClose(browsing, () => setBrowsing(false));

  return (
    <>
      <div className="space-y-3">
        <ScanPathInputRow
          dirPath={ctrl.dirPath}
          scanning={ctrl.scanning}
          adopting={ctrl.adopting || ctrl.adoptingPath !== null}
          onChangePath={ctrl.setDirPath}
          onBrowse={() => setBrowsing(true)}
          onScan={() => void ctrl.handleScan()}
        />
        {ctrl.error && <div role="alert" data-testid="scan-dir-error" className="text-[13px] text-destructive">{ctrl.error}</div>}
        {ctrl.notice && <div role="status" data-testid="scan-bound-notice" className="text-[13px] text-success">{ctrl.notice}</div>}
        {ctrl.result && (
          <ScanResultsSection
            result={ctrl.result}
            adoptedPaths={ctrl.adoptedPaths}
            selectedPaths={ctrl.selectedPaths}
            selectedMatchedCount={ctrl.selectedCount}
            hasMatchedCandidates={ctrl.matchedCount > 0}
            adopting={ctrl.adopting || ctrl.adoptingPath !== null}
            adoptingPath={ctrl.adoptingPath}
            onToggleCandidate={ctrl.toggleCandidate}
            onUseLocal={(cand) => void ctrl.handleUseLocal(cand)}
            onAdoptSelected={() => void ctrl.handleAdoptSelected()}
          />
        )}
      </div>
      {browsing && (
        <FileTreeBrowser
          mode="directory"
          container={pickerContainer}
          onSelect={(selected) => {
            ctrl.setDirPath(selected);
            setBrowsing(false);
          }}
          onCancel={() => setBrowsing(false)}
        />
      )}
    </>
  );
}
