// Two small dialogs of the tool page (P2-E E3): point a tool at the customer's own
// program, and acknowledge the license of a license-bound tool. A refused call keeps
// the dialog open with the backend's reason beside the field; nothing is closed until
// the backend has accepted.
"use client";

import React, { useState } from "react";

import { FileTreeBrowser } from "@/components/thread/file-tree-browser";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { useToolSupplyT, type ToolSupplyKey } from "@/i18n/tool-supply";
import {
  SupplyError,
  setToolLicense,
  setToolPath,
  type SupplyAnswer,
} from "@/lib/tool-registry/supply";

type Ts = (key: ToolSupplyKey, params?: Record<string, string | number>) => string;

/** A failed call in words: the backend's reason for a refusal, ours for the rest. */
export function supplyErrorText(e: unknown, ts: Ts): string {
  if (e instanceof SupplyError) {
    if (e.kind === "refused" && e.reasons.length > 0) return e.reasons.join("；");
    if (e.kind === "timeout") return ts("supply.error.timeout");
    if (e.kind === "network") return ts("supply.error.network");
  }
  return ts("supply.error.generic");
}

const PATH_PLACEHOLDER_KEY: Record<"linux" | "windows" | "darwin", ToolSupplyKey> = {
  linux: "supply.path.placeholderLinux",
  darwin: "supply.path.placeholderDarwin",
  windows: "supply.path.placeholder",
};

export function PathDialog({
  tool, label, threadId, platform, pickerContainer, onClose, onSaved,
}: {
  tool: string;
  label: string;
  threadId: string | null;
  platform?: "linux" | "windows" | "darwin";
  pickerContainer?: Element | null;
  onClose: () => void;
  onSaved: (answer: SupplyAnswer) => Promise<void>;
}) {
  const ts = useToolSupplyT();
  const [path, setPath] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [browsing, setBrowsing] = useState(false);
  const placeholderKey: ToolSupplyKey = platform
    ? PATH_PLACEHOLDER_KEY[platform]
    : "supply.path.placeholder";

  const save = async () => {
    if (busy || !path.trim()) return;
    setBusy(true);
    setError(null);
    try {
      const answer = await setToolPath(tool, path.trim(), threadId);
      await onSaved(answer);
    } catch (e) {
      setError(supplyErrorText(e, ts));
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <Dialog open onOpenChange={(open) => { if (!open && !busy) onClose(); }}>
        <DialogContent className="h-fit w-[min(34rem,94vw)] gap-3 p-5" data-testid="supply-path-dialog">
          <DialogTitle>{ts("supply.path.title", { tool: label })}</DialogTitle>
          <DialogDescription className="text-[13px] text-fg-muted">
            {ts("supply.path.hint")}
          </DialogDescription>
          <div className="flex gap-2">
            <Input
              data-testid="supply-path-input"
              value={path}
              placeholder={ts(placeholderKey)}
              onChange={(e) => setPath(e.target.value)}
              disabled={busy}
              className="h-8 flex-1 bg-background font-mono text-[12px]"
            />
            <Button
              variant="outline" size="sm" type="button" disabled={busy}
              data-testid="supply-path-browse" onClick={() => setBrowsing(true)}
            >
              {ts("supply.path.browse")}
            </Button>
          </div>
          {error && (
            <div role="alert" data-testid="supply-path-error" className="text-[13px] text-destructive">
              {error}
            </div>
          )}
          <div className="flex justify-end gap-2">
            <Button variant="outline" size="sm" disabled={busy} onClick={onClose}>
              {ts("supply.dialog.cancel")}
            </Button>
            <Button size="sm" disabled={busy || !path.trim()} data-testid="supply-path-save" onClick={() => void save()}>
              {busy ? ts("supply.dialog.saving") : ts("supply.dialog.save")}
            </Button>
          </div>
        </DialogContent>
      </Dialog>
      {browsing && (
        <FileTreeBrowser
          mode="file"
          container={pickerContainer}
          onSelect={(p) => { setPath(p); setBrowsing(false); }}
          onCancel={() => setBrowsing(false)}
        />
      )}
    </>
  );
}

export function LicenseDialog({
  tool, label, threadId, initialConfirmed, initialExpires, onClose, onSaved,
}: {
  tool: string;
  label: string;
  threadId: string | null;
  initialConfirmed: boolean;
  initialExpires: string | null;
  onClose: () => void;
  onSaved: (answer: SupplyAnswer) => Promise<void>;
}) {
  const ts = useToolSupplyT();
  const [confirmed, setConfirmed] = useState(initialConfirmed);
  const [expires, setExpires] = useState(initialExpires ?? "");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const save = async () => {
    if (busy) return;
    setBusy(true);
    setError(null);
    try {
      await onSaved(await setToolLicense(tool, confirmed, expires || null, threadId));
    } catch (e) {
      setError(supplyErrorText(e, ts));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog open onOpenChange={(open) => { if (!open && !busy) onClose(); }}>
      <DialogContent className="h-fit w-[min(30rem,94vw)] gap-3 p-5" data-testid="supply-license-dialog">
        <DialogTitle>{ts("supply.license.title", { tool: label })}</DialogTitle>
        <DialogDescription className="text-[13px] text-fg-muted">
          {ts("supply.license.note")}
        </DialogDescription>
        <label className="flex items-center gap-2 text-[13px]">
          <input
            type="checkbox" data-testid="supply-license-confirmed" checked={confirmed}
            disabled={busy} onChange={(e) => setConfirmed(e.target.checked)}
          />
          {ts("supply.license.confirmed")}
        </label>
        <label className="flex items-center gap-2 text-[13px]">
          {ts("supply.license.expires")}
          <Input
            type="date" data-testid="supply-license-expires" value={expires} disabled={busy}
            onChange={(e) => setExpires(e.target.value)} className="h-8 w-44 bg-background text-[12px]"
          />
        </label>
        {error && (
          <div role="alert" data-testid="supply-license-error" className="text-[13px] text-destructive">
            {error}
          </div>
        )}
        <div className="flex justify-end gap-2">
          <Button variant="outline" size="sm" disabled={busy} onClick={onClose}>
            {ts("supply.dialog.cancel")}
          </Button>
          <Button size="sm" disabled={busy} data-testid="supply-license-save" onClick={() => void save()}>
            {busy ? ts("supply.dialog.saving") : ts("supply.dialog.save")}
          </Button>
        </div>
      </DialogContent>
    </Dialog>
  );
}
