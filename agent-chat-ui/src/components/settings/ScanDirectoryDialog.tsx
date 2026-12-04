"use client";

import React, { useEffect, useRef, useState } from "react";

import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { useToolSetupT } from "@/i18n/tool-setup";
import type {
  AddScanDirResponse,
  ScanDirRequest,
  ScanDirResponse,
  ScanDirsResponse,
} from "@/lib/tool-registry/setup";
import {
  adoptRestrictedTool,
  type AdoptRestrictedRequest,
  type AdoptRestrictedResponse,
} from "@/lib/tool-registry/setup-adopt";
import { ScanDirectoryContent } from "./ScanDirectoryContent";
import { ScanDirsManager } from "./ScanDirsManager";

type ScanDirectoryDialogProps = {
  open: boolean;
  defaultDirs?: readonly string[];
  customDirs?: readonly string[];
  pickerContainer?: Element | null;
  onScan: (req: ScanDirRequest) => Promise<ScanDirResponse>;
  onAdopt?: (name: string, req: AdoptRestrictedRequest) => Promise<AdoptRestrictedResponse>;
  onAddCustomScanDir?: (path: string) => Promise<AddScanDirResponse>;
  onRemoveCustomScanDir?: (path: string) => Promise<ScanDirsResponse>;
  onClose: () => void;
};

export function ScanDirectoryDialog({
  open,
  defaultDirs = [],
  customDirs = [],
  pickerContainer,
  onScan,
  onAdopt = adoptRestrictedTool,
  onAddCustomScanDir,
  onRemoveCustomScanDir,
  onClose,
}: ScanDirectoryDialogProps) {
  const t = useToolSetupT();
  const [contentEl, setContentEl] = useState<HTMLDivElement | null>(null);
  const [busy, setBusy] = useState(false);
  const [addedScanResult, setAddedScanResult] = useState<ScanDirResponse | null>(null);
  const sessionEpochRef = useRef(0);
  const portalTarget = contentEl ?? pickerContainer;

  // Bump session epoch and reset transient state on every open/close transition to prevent ABA leaks.
  useEffect(() => {
    sessionEpochRef.current += 1;
    setAddedScanResult(null);
    setBusy(false);
  }, [open]);

  const handleAddCustomDir = async (path: string): Promise<AddScanDirResponse> => {
    const epoch = sessionEpochRef.current;
    const res = await onAddCustomScanDir!(path);
    if (sessionEpochRef.current === epoch) setAddedScanResult(res.scan);
    return res;
  };

  const handleRemoveCustomDir = async (path: string): Promise<ScanDirsResponse> => {
    const epoch = sessionEpochRef.current;
    const res = await onRemoveCustomScanDir!(path);
    if (sessionEpochRef.current === epoch) setAddedScanResult(null);
    return res;
  };

  return (
    <Dialog open={open} onOpenChange={(next) => { if (!next && !busy) onClose(); }}>
      <DialogContent
        ref={setContentEl}
        className="max-h-[86dvh] w-[min(42rem,94vw)] gap-3 overflow-y-auto p-5"
        data-testid="scan-directory-dialog"
      >
        <DialogTitle>{t("setup.scan.title")}</DialogTitle>
        <DialogDescription className="text-[13px] text-fg-muted">
          {t("setup.scan.desc")}
        </DialogDescription>
        {onAddCustomScanDir && onRemoveCustomScanDir && (
          <ScanDirsManager
            defaultDirs={defaultDirs}
            customDirs={customDirs}
            pickerContainer={portalTarget}
            disabled={busy}
            onAddDir={handleAddCustomDir}
            onRemoveDir={handleRemoveCustomDir}
          />
        )}
        <ScanDirectoryContent
          pickerContainer={portalTarget}
          externalResult={addedScanResult}
          onScan={onScan}
          onAdopt={onAdopt}
          onBusyChange={setBusy}
        />
        <div className="flex justify-end pt-1">
          <Button type="button" variant="outline" size="sm" disabled={busy} onClick={onClose}>
            {t("setup.scan.close")}
          </Button>
        </div>
      </DialogContent>
    </Dialog>
  );
}
