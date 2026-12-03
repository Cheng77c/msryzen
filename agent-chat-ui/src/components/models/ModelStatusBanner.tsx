"use client";

import { useModelsT } from "@/i18n/models";
import type { ModelStatusReason } from "@/lib/models";

type ModelStatusBannerProps = {
  usable: boolean;
  reason: ModelStatusReason | null | undefined;
  missingEnvVar?: string | null;
};

export function ModelStatusBanner({ usable, reason, missingEnvVar }: ModelStatusBannerProps) {
  const t = useModelsT();
  if (usable || !reason || reason === "ok") return null;

  if (reason === "unconfigured") {
    return (
      <div
        role="status"
        data-testid="models-status-banner"
        data-status-reason="unconfigured"
        className="mb-4 rounded-xl border border-brand/30 bg-brand/5 px-4 py-3 text-sm"
      >
        <p className="font-semibold text-foreground">{t("firstRunTitle")}</p>
        <p className="mt-1 text-fg-muted">{t("firstRunDesc")}</p>
      </div>
    );
  }

  let message = t("statusInvalid");
  if (reason === "missing_secret") {
    message = missingEnvVar ? t("envVarInvisible", { name: missingEnvVar }) : t("statusMissingSecret");
  }
  return (
    <div
      role="alert"
      data-testid="models-status-banner"
      data-status-reason={reason}
      className="mb-4 rounded-xl border border-danger/30 bg-danger/5 px-4 py-3 text-sm text-danger"
    >
      <p>{message}</p>
    </div>
  );
}
