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
  type AcademicProfile,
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

type NesvilabFormProps = VendorProps & {
  tool: RestrictedToolCatalogSpec;
  initialProfile: AcademicProfile | null;
  busy: boolean;
  onRequestCode: (req: RestrictedAcquireRequest) => Promise<string | null>;
  onDownload: (req: RestrictedAcquireRequest) => Promise<void>;
  onCancel: () => void;
};

const EMPTY_PROFILE: AcademicProfile = {
  first_name: "",
  last_name: "",
  email: "",
  institution: "",
};

function NesvilabStepB({
  email,
  code,
  busy,
  canDownload,
  vendorLicenses,
  acceptedVendors,
  onCodeChange,
  onToggleVendor,
  onBack,
  onCancel,
  onDownload,
}: {
  email: string;
  code: string;
  busy: boolean;
  canDownload: boolean;
  vendorLicenses: readonly ResolvedVendorLicense[];
  acceptedVendors: ReadonlySet<string>;
  onCodeChange: (value: string) => void;
  onToggleVendor: (id: string, checked: boolean) => void;
  onBack: () => void;
  onCancel: () => void;
  onDownload: () => void;
}) {
  const t = useToolSetupT();
  return (
    <div className="space-y-3" data-testid="nesvilab-step-b">
      <div className="text-[13px] font-medium text-foreground">
        {t("setup.restricted.nesvilab.stepB")}
      </div>
      <div className="rounded-lg border border-line bg-surface-2 px-3 py-2 text-[13px] text-fg-muted">
        {t("setup.restricted.nesvilab.codeSent", { email })}
      </div>
      <label className="flex flex-col gap-1 text-[13px]">
        <span>{t("setup.restricted.nesvilab.codeLabel")}</span>
        <Input
          data-testid="nesvilab-code-input"
          value={code}
          disabled={busy}
          placeholder={t("setup.restricted.nesvilab.codePlaceholder")}
          onChange={(e) => onCodeChange(e.target.value)}
          className="h-8 bg-background font-mono text-[12px]"
        />
      </label>
      <VendorLicenseChecklist
        licenses={vendorLicenses}
        accepted={acceptedVendors}
        disabled={busy}
        testIdPrefix="restricted-vendor"
        heading={t("setup.restricted.vendorRequired")}
        onToggle={onToggleVendor}
      />
      <div className="flex justify-between gap-2 pt-1">
        <Button type="button" variant="outline" size="sm" disabled={busy} onClick={onBack}>
          {t("setup.restricted.nesvilab.backStepA")}
        </Button>
        <div className="flex gap-2">
          <Button type="button" variant="outline" size="sm" disabled={busy} onClick={onCancel}>
            {t("setup.restricted.cancel")}
          </Button>
          <Button
            type="button"
            size="sm"
            disabled={!canDownload}
            data-testid="nesvilab-download"
            onClick={onDownload}
          >
            {busy ? t("setup.restricted.submitting") : t("setup.restricted.nesvilab.download")}
          </Button>
        </div>
      </div>
    </div>
  );
}

function NesvilabStepA({
  tool,
  profile,
  saveProfile,
  acceptedAgreements,
  busy,
  canSend,
  onProfileChange,
  onSaveProfileChange,
  onToggleAgreement,
  onCancel,
  onSend,
}: {
  tool: RestrictedToolCatalogSpec;
  profile: AcademicProfile;
  saveProfile: boolean;
  acceptedAgreements: ReadonlySet<string>;
  busy: boolean;
  canSend: boolean;
  onProfileChange: (patch: Partial<AcademicProfile>) => void;
  onSaveProfileChange: (checked: boolean) => void;
  onToggleAgreement: (id: string, checked: boolean) => void;
  onCancel: () => void;
  onSend: () => void;
}) {
  const t = useToolSetupT();
  return (
    <div className="space-y-3" data-testid="nesvilab-step-a">
      <div className="text-[13px] font-medium text-foreground">
        {t("setup.restricted.nesvilab.stepA")}
      </div>
      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
        <label className="flex flex-col gap-1 text-[12px]">
          <span>{t("setup.restricted.nesvilab.firstName")}</span>
          <Input
            data-testid="nesvilab-first-name"
            value={profile.first_name}
            disabled={busy}
            onChange={(e) => onProfileChange({ first_name: e.target.value })}
            className="h-8 bg-background text-[13px]"
          />
        </label>
        <label className="flex flex-col gap-1 text-[12px]">
          <span>{t("setup.restricted.nesvilab.lastName")}</span>
          <Input
            data-testid="nesvilab-last-name"
            value={profile.last_name}
            disabled={busy}
            onChange={(e) => onProfileChange({ last_name: e.target.value })}
            className="h-8 bg-background text-[13px]"
          />
        </label>
        <label className="flex flex-col gap-1 text-[12px]">
          <span>{t("setup.restricted.nesvilab.email")}</span>
          <Input
            type="email"
            data-testid="nesvilab-email"
            value={profile.email}
            disabled={busy}
            onChange={(e) => onProfileChange({ email: e.target.value })}
            className="h-8 bg-background text-[13px]"
          />
        </label>
        <label className="flex flex-col gap-1 text-[12px]">
          <span>{t("setup.restricted.nesvilab.institution")}</span>
          <Input
            data-testid="nesvilab-institution"
            value={profile.institution}
            disabled={busy}
            onChange={(e) => onProfileChange({ institution: e.target.value })}
            className="h-8 bg-background text-[13px]"
          />
        </label>
      </div>
      <label className="flex items-center gap-2 text-[12px] text-fg-muted">
        <input
          type="checkbox"
          data-testid="nesvilab-save-profile"
          checked={saveProfile}
          disabled={busy}
          onChange={(e) => onSaveProfileChange(e.target.checked)}
        />
        {t("setup.restricted.nesvilab.saveProfile")}
      </label>
      <div className="space-y-2 rounded-lg border border-line bg-surface-2 p-3">
        <div className="text-[12px] font-medium text-foreground">
          {t("setup.restricted.nesvilab.agreementsTitle")}
        </div>
        {tool.agreements.map((ag) => (
          <label key={ag.id} className="flex items-start gap-2 text-[13px]">
            <input
              type="checkbox"
              className="mt-1"
              data-testid={`restricted-agreement-${ag.id}`}
              checked={acceptedAgreements.has(ag.id)}
              disabled={busy}
              onChange={(e) => onToggleAgreement(ag.id, e.target.checked)}
            />
            <span className="flex flex-wrap items-center gap-x-2">
              <span>{ag.label}</span>
              {isSafeHttpUrl(ag.url) && (
                <a
                  href={ag.url}
                  target="_blank"
                  rel="noreferrer noopener"
                  className="inline-flex items-center gap-0.5 text-[12px] text-brand underline"
                >
                  {t("setup.restricted.nesvilab.viewPdf")}
                  <ExternalLink className="size-3" aria-hidden />
                </a>
              )}
            </span>
          </label>
        ))}
      </div>
      <div className="flex justify-end gap-2 pt-1">
        <Button type="button" variant="outline" size="sm" disabled={busy} onClick={onCancel}>
          {t("setup.restricted.cancel")}
        </Button>
        <Button
          type="button"
          size="sm"
          disabled={!canSend}
          data-testid="nesvilab-request-code"
          onClick={onSend}
        >
          {busy ? t("setup.restricted.nesvilab.sending") : t("setup.restricted.nesvilab.sendCode")}
        </Button>
      </div>
    </div>
  );
}

export function NesvilabAcquireForm({
  tool,
  initialProfile,
  busy,
  vendorLicenses,
  acceptedVendors,
  onToggleVendor,
  onRequestCode,
  onDownload,
  onCancel,
}: NesvilabFormProps) {
  const [step, setStep] = useState<"a" | "b">("a");
  const [profile, setProfile] = useState<AcademicProfile>(initialProfile ?? EMPTY_PROFILE);
  const [saveProfile, setSaveProfile] = useState(true);
  const [acceptedAgreements, setAcceptedAgreements] = useState<Set<string>>(() => new Set());
  const [sentEmail, setSentEmail] = useState("");
  const [code, setCode] = useState("");

  const allAgreementsAccepted = tool.agreements.every((ag) => acceptedAgreements.has(ag.id));
  const allVendorsAccepted = vendorLicenses.every((v) => acceptedVendors.has(v.id));
  const profileComplete =
    profile.first_name.trim().length > 0 &&
    profile.last_name.trim().length > 0 &&
    profile.email.trim().length > 0 &&
    profile.institution.trim().length > 0;

  const toggleAgreement = (id: string, checked: boolean) => {
    setAcceptedAgreements((prev) => {
      const next = new Set(prev);
      if (checked) next.add(id);
      else next.delete(id);
      return next;
    });
  };

  const handleRequestCode = async () => {
    const email = await onRequestCode({
      mode: "nesvilab_upgrader",
      action: "request_code",
      accepted_agreements: [...acceptedAgreements],
      profile: {
        first_name: profile.first_name.trim(),
        last_name: profile.last_name.trim(),
        email: profile.email.trim(),
        institution: profile.institution.trim(),
      },
      save_profile: saveProfile,
    });
    if (email !== null) {
      setSentEmail(email);
      setStep("b");
    }
  };

  const handleDownload = async () => {
    await onDownload({
      mode: "nesvilab_upgrader",
      action: "download",
      accepted_agreements: [...acceptedAgreements],
      accepted_vendor_licenses: [...acceptedVendors],
      verification_code: code.trim(),
    });
  };

  if (step === "b") {
    return (
      <NesvilabStepB
        email={sentEmail || profile.email}
        code={code}
        busy={busy}
        canDownload={!busy && code.trim().length > 0 && allAgreementsAccepted && allVendorsAccepted}
        vendorLicenses={vendorLicenses}
        acceptedVendors={acceptedVendors}
        onCodeChange={setCode}
        onToggleVendor={onToggleVendor}
        onBack={() => setStep("a")}
        onCancel={onCancel}
        onDownload={() => void handleDownload()}
      />
    );
  }

  return (
    <NesvilabStepA
      tool={tool}
      profile={profile}
      saveProfile={saveProfile}
      acceptedAgreements={acceptedAgreements}
      busy={busy}
      canSend={!busy && profileComplete && allAgreementsAccepted}
      onProfileChange={(patch) => setProfile((prev) => ({ ...prev, ...patch }))}
      onSaveProfileChange={setSaveProfile}
      onToggleAgreement={toggleAgreement}
      onCancel={onCancel}
      onSend={() => void handleRequestCode()}
    />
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
