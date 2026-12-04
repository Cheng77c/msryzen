"use client";

import React, { useState } from "react";
import { FolderPlus, Trash2 } from "lucide-react";

import { FileTreeBrowser } from "@/components/thread/file-tree-browser";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { useEscapeClose } from "@/hooks/use-escape-close";
import { useToolSetupT } from "@/i18n/tool-setup";
import type {
  AddScanDirResponse,
  ScanDirResponse,
  ScanDirsResponse,
} from "@/lib/tool-registry/setup";
import { describeSetupError } from "./tool-setup-helpers";

export type ScanDirsManagerProps = {
  defaultDirs: readonly string[];
  customDirs: readonly string[];
  pickerContainer?: Element | null;
  disabled?: boolean;
  onAddDir: (path: string) => Promise<AddScanDirResponse>;
  onRemoveDir: (path: string) => Promise<ScanDirsResponse>;
  onScanResult?: (scan: ScanDirResponse) => void;
};

function CustomDirsList({
  customDirs,
  busy,
  onRemove,
}: {
  customDirs: readonly string[];
  busy: boolean;
  onRemove: (dir: string) => void;
}) {
  const t = useToolSetupT();
  return (
    <div className="space-y-1">
      <div className="text-[11px] text-fg-muted">{t("setup.scanDirs.customLabel")}</div>
      {customDirs.length === 0 ? (
        <div data-testid="scan-custom-dirs" className="text-[12px] text-fg-subtle">
          {t("setup.scanDirs.customEmpty")}
        </div>
      ) : (
        <ul data-testid="scan-custom-dirs" className="space-y-1">
          {customDirs.map((dir, idx) => (
            <li
              key={dir}
              data-testid={`scan-custom-dir-item-${idx}`}
              className="flex items-center justify-between gap-2 rounded-md border border-line bg-card px-2.5 py-1 text-[12px]"
            >
              <span className="min-w-0 flex-1 truncate font-mono text-foreground" title={dir}>
                {dir}
              </span>
              <Button
                type="button"
                variant="ghost"
                size="sm"
                className="h-6 px-2 text-[11px] text-fg-muted hover:text-destructive"
                disabled={busy}
                data-testid={`scan-custom-dir-remove-${idx}`}
                data-path={dir}
                onClick={() => onRemove(dir)}
              >
                <Trash2 className="mr-1 size-3" aria-hidden />
                {t("setup.scanDirs.remove")}
              </Button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

export function ScanDirsManager({
  defaultDirs,
  customDirs,
  pickerContainer,
  disabled = false,
  onAddDir,
  onRemoveDir,
  onScanResult,
}: ScanDirsManagerProps) {
  const t = useToolSetupT();
  const [dirPath, setDirPath] = useState("");
  const [adding, setAdding] = useState(false);
  const [removingPath, setRemovingPath] = useState<string | null>(null);
  const [browsing, setBrowsing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEscapeClose(browsing, () => setBrowsing(false));

  const busy = disabled || adding || removingPath !== null;

  const handleAdd = async () => {
    const trimmed = dirPath.trim();
    if (busy || !trimmed) return;
    setAdding(true);
    setError(null);
    try {
      const res = await onAddDir(trimmed);
      setDirPath("");
      onScanResult?.(res.scan);
    } catch (err) {
      setError(describeSetupError(err, t).message);
    } finally {
      setAdding(false);
    }
  };

  const handleRemove = async (target: string) => {
    if (busy) return;
    setRemovingPath(target);
    setError(null);
    try {
      await onRemoveDir(target);
    } catch (err) {
      setError(describeSetupError(err, t).message);
    } finally {
      setRemovingPath(null);
    }
  };

  return (
    <>
      <div className="space-y-2.5 rounded-lg border border-line bg-surface-2 p-3">
        <div className="text-[12px] font-medium text-foreground">{t("setup.scanDirs.title")}</div>

        {defaultDirs.length > 0 && (
          <div className="space-y-1">
            <div className="text-[11px] text-fg-muted">{t("setup.scanDirs.defaultLabel")}</div>
            <div data-testid="scan-default-dirs" className="flex flex-wrap gap-1.5">
              {defaultDirs.map((dir) => (
                <span
                  key={dir}
                  className="rounded-md border border-line bg-card px-2 py-0.5 font-mono text-[11px] text-fg-muted"
                >
                  {dir}
                </span>
              ))}
            </div>
          </div>
        )}

        <CustomDirsList
          customDirs={customDirs}
          busy={busy}
          onRemove={(dir) => void handleRemove(dir)}
        />

        <div className="flex flex-wrap gap-2 pt-0.5">
          <Input
            data-testid="scan-custom-dir-input"
            value={dirPath}
            disabled={busy}
            placeholder={t("setup.scanDirs.addPlaceholder")}
            onChange={(e) => setDirPath(e.target.value)}
            className="h-8 min-w-[200px] flex-1 bg-background font-mono text-[12px]"
          />
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={busy}
            data-testid="scan-custom-dir-browse"
            onClick={() => setBrowsing(true)}
          >
            {t("setup.scan.browse")}
          </Button>
          <Button
            type="button"
            size="sm"
            disabled={busy || !dirPath.trim()}
            data-testid="scan-custom-dir-add"
            onClick={() => void handleAdd()}
          >
            <FolderPlus className="mr-1 size-3.5" aria-hidden />
            {adding ? t("setup.scanDirs.adding") : t("setup.scanDirs.addButton")}
          </Button>
        </div>

        {error && (
          <div role="alert" data-testid="scan-custom-dir-error" className="text-[12px] text-destructive">
            {error}
          </div>
        )}
      </div>

      {browsing && (
        <FileTreeBrowser
          mode="directory"
          container={pickerContainer}
          onSelect={(selected) => {
            setDirPath(selected);
            setBrowsing(false);
          }}
          onCancel={() => setBrowsing(false)}
        />
      )}
    </>
  );
}
