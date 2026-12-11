"use client";

import React, { useState } from "react";
import { ExternalLink } from "lucide-react";

import { FileTreeBrowser } from "@/components/thread/file-tree-browser";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { useEscapeClose } from "@/hooks/use-escape-close";
import { useToolSetupT } from "@/i18n/tool-setup";
import {
  isSafeHttpUrl,
  type ResolvedVendorLicense,
  type RestrictedAcquireRequest,
  type RestrictedToolCatalogSpec,
} from "@/lib/tool-registry/setup";
import { VendorLicenseChecklist } from "./VendorLicenseChecklist";
import { displayToolName } from "./tool-setup-helpers";

type VendorProps = {
  vendorLicenses: readonly ResolvedVendorLicense[];
  acceptedVendors: ReadonlySet<string>;
  onToggleVendor: (id: string, checked: boolean) => void;
};

type GuidedStartFormProps = {
  busy: boolean;
  onStart: () => void;
  onCancel: () => void;
};

export function GuidedStartForm({ busy, onStart, onCancel }: GuidedStartFormProps) {
  const t = useToolSetupT();
  return (
    <div className="space-y-3">
      <p data-testid="restricted-guided-desc" className="text-[13px] text-fg-muted">
        {t("setup.guided.dialogDesc")}
      </p>
      <div className="flex justify-end gap-2 pt-1">
        <Button type="button" variant="outline" size="sm" disabled={busy} onClick={onCancel}>
          {t("setup.restricted.cancel")}
        </Button>
        <Button type="button" size="sm" disabled={busy} data-testid="restricted-guided-start" onClick={onStart}>
          {busy ? t("setup.guided.starting") : t("setup.guided.start")}
        </Button>
      </div>
    </div>
  );
}

type DirectOrUrlFormProps = VendorProps & {
  tool: RestrictedToolCatalogSpec;
  mode: "direct_license" | "url";
  busy: boolean;
  onSubmit: (req: RestrictedAcquireRequest) => Promise<void>;
  onCancel: () => void;
};

export function DirectOrUrlAcquireForm({
  tool,
  mode,
  busy,
  vendorLicenses,
  acceptedVendors,
  onToggleVendor,
  onSubmit,
  onCancel,
}: DirectOrUrlFormProps) {
  const t = useToolSetupT();
  const [url, setUrl] = useState("");
  const [acceptedLicense, setAcceptedLicense] = useState(false);

  const label = displayToolName(tool.name);
  const allVendorsAccepted = vendorLicenses.every((v) => acceptedVendors.has(v.id));
  const needsUrl = mode === "url";
  const canSubmit = !busy && acceptedLicense && allVendorsAccepted && (!needsUrl || url.trim().length > 0);
  const registerHref = isSafeHttpUrl(tool.register_url) ? tool.register_url : tool.official_url;

  return (
    <div className="space-y-3">
      <p className="text-[13px] text-fg-muted">
        {needsUrl ? t("setup.restricted.url.desc") : t("setup.restricted.direct.desc")}
      </p>
      {needsUrl && isSafeHttpUrl(registerHref) && (
        <a
          href={registerHref}
          target="_blank"
          rel="noreferrer noopener"
          data-testid="restricted-register-link"
          className="inline-flex items-center gap-1 text-[13px] font-medium text-brand underline"
        >
          {t("setup.restricted.registerLink")}
          <ExternalLink className="size-3.5" aria-hidden />
        </a>
      )}
      {needsUrl && (
        <label className="flex flex-col gap-1 text-[13px]">
          <span>{t("setup.restricted.url.label")}</span>
          <Input
            data-testid="restricted-url-input"
            value={url}
            disabled={busy}
            placeholder={t("setup.restricted.url.placeholder")}
            onChange={(e) => setUrl(e.target.value)}
            className="h-8 bg-background font-mono text-[12px]"
          />
        </label>
      )}
      <label className="flex items-start gap-2 text-[13px]">
        <input
          type="checkbox"
          className="mt-1"
          data-testid="restricted-accept-license"
          checked={acceptedLicense}
          disabled={busy}
          onChange={(e) => setAcceptedLicense(e.target.checked)}
        />
        <span>{t("setup.restricted.acceptLicense", { tool: label })}</span>
      </label>
      <VendorLicenseChecklist
        licenses={vendorLicenses}
        accepted={acceptedVendors}
        disabled={busy}
        testIdPrefix="restricted-vendor"
        heading={t("setup.restricted.vendorRequired")}
        onToggle={onToggleVendor}
      />
      <div className="flex justify-end gap-2 pt-1">
        <Button type="button" variant="outline" size="sm" disabled={busy} onClick={onCancel}>
          {t("setup.restricted.cancel")}
        </Button>
        <Button
          type="button"
          size="sm"
          disabled={!canSubmit}
          data-testid={needsUrl ? "restricted-url-submit" : "restricted-direct-submit"}
          onClick={() =>
            void onSubmit({
              mode,
              accepted_licenses: true,
              accepted_vendor_licenses: [...acceptedVendors],
              ...(needsUrl ? { url: url.trim() } : {}),
            })
          }
        >
          {busy ? t("setup.restricted.submitting") : t("setup.restricted.downloadBtn")}
        </Button>
      </div>
    </div>
  );
}

type LocalAcquireFormProps = VendorProps & {
  tool: RestrictedToolCatalogSpec;
  busy: boolean;
  pickerContainer?: Element | null;
  onSubmit: (req: RestrictedAcquireRequest) => Promise<void>;
  onCancel: () => void;
};

export function LocalImportAcquireForm({
  tool,
  busy,
  pickerContainer,
  vendorLicenses,
  acceptedVendors,
  onToggleVendor,
  onSubmit,
  onCancel,
}: LocalAcquireFormProps) {
  const t = useToolSetupT();
  const [localPath, setLocalPath] = useState("");
  const [linkInPlace, setLinkInPlace] = useState(true);
  const [acceptedLicense, setAcceptedLicense] = useState(false);
  const [browsing, setBrowsing] = useState(false);
  useEscapeClose(browsing, () => setBrowsing(false));

  const label = displayToolName(tool.name);
  const allVendorsAccepted = vendorLicenses.every((v) => acceptedVendors.has(v.id));
  const canSubmit = !busy && localPath.trim().length > 0 && acceptedLicense && allVendorsAccepted;

  return (
    <>
      <div className="space-y-3">
        <p className="text-[13px] text-fg-muted">{t("setup.restricted.local.desc")}</p>
        <div className="space-y-1">
          <div className="text-[12px] text-foreground">{t("setup.restricted.local.pathLabel")}</div>
          <div className="flex gap-2">
            <Input
              data-testid="restricted-local-path"
              value={localPath}
              disabled={busy}
              placeholder={t("setup.restricted.local.pathPlaceholder")}
              onChange={(e) => setLocalPath(e.target.value)}
              className="h-8 flex-1 bg-background font-mono text-[12px]"
            />
            <Button
              type="button"
              variant="outline"
              size="sm"
              disabled={busy}
              data-testid="restricted-local-browse"
              onClick={() => setBrowsing(true)}
            >
              {t("setup.restricted.local.browse")}
            </Button>
          </div>
        </div>
        <label className="flex items-center gap-2 text-[13px]">
          <input
            type="checkbox"
            data-testid="restricted-link-toggle"
            checked={linkInPlace}
            disabled={busy}
            onChange={(e) => setLinkInPlace(e.target.checked)}
          />
          {t("setup.restricted.local.linkLabel")}
        </label>
        <label className="flex items-start gap-2 text-[13px]">
          <input
            type="checkbox"
            className="mt-1"
            data-testid="restricted-local-accept-license"
            checked={acceptedLicense}
            disabled={busy}
            onChange={(e) => setAcceptedLicense(e.target.checked)}
          />
          <span>{t("setup.restricted.acceptLicense", { tool: label })}</span>
        </label>
        <VendorLicenseChecklist
          licenses={vendorLicenses}
          accepted={acceptedVendors}
          disabled={busy}
          testIdPrefix="restricted-vendor"
          heading={t("setup.restricted.vendorRequired")}
          onToggle={onToggleVendor}
        />
        <div className="flex justify-end gap-2 pt-1">
          <Button type="button" variant="outline" size="sm" disabled={busy} onClick={onCancel}>
            {t("setup.restricted.cancel")}
          </Button>
          <Button
            type="button"
            size="sm"
            disabled={!canSubmit}
            data-testid="restricted-local-submit"
            onClick={() =>
              void onSubmit({
                mode: "local_path",
                path: localPath.trim(),
                link: linkInPlace,
                accepted_licenses: true,
                accepted_vendor_licenses: [...acceptedVendors],
              })
            }
          >
            {busy ? t("setup.restricted.submitting") : t("setup.restricted.local.submit")}
          </Button>
        </div>
      </div>
      {browsing && (
        <FileTreeBrowser
          mode="file"
          container={pickerContainer}
          onSelect={(selected) => {
            setLocalPath(selected);
            setBrowsing(false);
          }}
          onCancel={() => setBrowsing(false)}
        />
      )}
    </>
  );
}
