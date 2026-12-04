"use client";

import React from "react";

import { useToolSetupT } from "@/i18n/tool-setup";
import type { ResolvedVendorLicense } from "@/lib/tool-registry/setup";
import { displayVendorName } from "./tool-setup-helpers";

type VendorLicenseChecklistProps = {
  licenses: readonly ResolvedVendorLicense[];
  accepted: ReadonlySet<string>;
  disabled?: boolean;
  testIdPrefix: string;
  heading?: string;
  onToggle: (vendorId: string, checked: boolean) => void;
};

export function VendorLicenseChecklist({
  licenses,
  accepted,
  disabled = false,
  testIdPrefix,
  heading,
  onToggle,
}: VendorLicenseChecklistProps) {
  const t = useToolSetupT();
  if (licenses.length === 0) return null;

  return (
    <div className="space-y-2 rounded-lg border border-line bg-surface-2 p-3">
      {heading && <div className="text-[13px] font-medium text-foreground">{heading}</div>}
      <div className="space-y-2">
        {licenses.map((lic) => {
          const checked = accepted.has(lic.id);
          return (
            <label key={lic.id} className="flex items-start gap-2 text-[13px] text-foreground">
              <input
                type="checkbox"
                className="mt-1"
                data-testid={`${testIdPrefix}-${lic.id}`}
                checked={checked}
                disabled={disabled}
                onChange={(e) => onToggle(lic.id, e.target.checked)}
              />
              <span className="space-y-0.5">
                <span className="block font-medium">
                  {t("setup.wizard.step4.vendorCheckbox", { vendor: displayVendorName(lic.id, t) })}
                </span>
                <span className="block text-[12px] text-fg-muted">{lic.summary}</span>
                {lic.copyright && (
                  <span className="block text-[11px] text-fg-subtle">{lic.copyright}</span>
                )}
              </span>
            </label>
          );
        })}
      </div>
    </div>
  );
}
