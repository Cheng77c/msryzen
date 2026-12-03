"use client";
import { useCallback, useEffect, useState } from "react";
import { ModelStatusBanner } from "@/components/models/ModelStatusBanner";
import { ProviderPanel, type RoleSaveNotice } from "@/components/models/ProviderPanel";
import { Button } from "@/components/ui/button";
import { useModelsT } from "@/i18n/models";
import {
  deleteVisionRole,
  getModelConfig,
  listPresets,
  ModelsApiError,
  saveRoleConfig,
  type ModelApiErrorItem,
  type ModelConfigState,
  type Preset,
  type RoleName,
  type RolePayload,
} from "@/lib/models";
import { useModelStatus } from "./model-status-context";
import { SettingsPageFrame } from "./shared";

type LoadError = { kind: "detail"; detail: string } | { kind: "fallback" } | null;

const findUnsetEnvVar = (
  warnings: ModelApiErrorItem[] | undefined,
  role?: RoleName,
): string | null => {
  if (!warnings?.length) return null;
  if (role) {
    const exact = warnings.find(
      (w) => w.code === "MODEL_ENV_VAR_UNSET" && w.path === `models.${role}.api_key` && w.env_var,
    );
    if (exact?.env_var) return exact.env_var;
  }
  const anyMatch = warnings.find((w) => w.code === "MODEL_ENV_VAR_UNSET" && w.env_var);
  return anyMatch?.env_var ?? null;
};

export function ModelsSection() {
  const t = useModelsT();
  const { applyConfig } = useModelStatus();
  const [config, setConfig] = useState<ModelConfigState | null>(null);
  const [presets, setPresets] = useState<Preset[]>([]);
  const [loadError, setLoadError] = useState<LoadError>(null);
  const [visionOpen, setVisionOpen] = useState(false);
  const [savedNotices, setSavedNotices] = useState<Partial<Record<RoleName, RoleSaveNotice>>>({});

  const load = useCallback(async () => {
    setLoadError(null);
    try {
      const [cfg, catalog] = await Promise.all([getModelConfig(), listPresets()]);
      setConfig(cfg);
      applyConfig(cfg);
      setPresets(catalog);
      setVisionOpen(Boolean(cfg.roles.vision));
    } catch (err) {
      setLoadError(
        err instanceof ModelsApiError && err.detail
          ? { kind: "detail", detail: err.detail }
          : { kind: "fallback" },
      );
    }
  }, [applyConfig]);

  useEffect(() => {
    void load();
  }, [load]);

  let error = "";
  if (loadError) {
    error = loadError.kind === "detail" ? loadError.detail : t("failed");
  }

  const clearNotice = (role: RoleName) => {
    setSavedNotices((prev) => (prev[role] ? { ...prev, [role]: undefined } : prev));
  };

  const handleSave = async (role: RoleName, payload: RolePayload) => {
    const rev = config?.revision ?? 0;
    try {
      const next = await saveRoleConfig(role, payload, rev);
      setConfig(next);
      applyConfig(next);
      const envVar = findUnsetEnvVar(next.warnings, role);
      setSavedNotices((prev) => ({
        ...prev,
        [role]: envVar ? { kind: "envUnset", envVar } : { kind: "ok" },
      }));
      return next;
    } catch (err) {
      if (err instanceof ModelsApiError && err.status === 409) {
        await load();
      }
      throw err;
    }
  };

  const handleDeleteVision = async () => {
    const rev = config?.revision ?? 0;
    const next = await deleteVisionRole(rev);
    setConfig(next);
    applyConfig(next);
    setVisionOpen(false);
  };

  const roles = config?.roles ?? {};
  const revision = config?.revision ?? 0;

  return (
    <SettingsPageFrame title={t("title")}>
      {error && (
        <p role="status" aria-live="polite" className="mb-3 text-sm text-danger">
          {error}
        </p>
      )}
      {config === null ? (
        <p role="status" className="text-sm text-muted-foreground">
          {t("loading")}
        </p>
      ) : (
        <div className="space-y-4 overflow-y-auto pr-1">
          <ModelStatusBanner
            usable={config.usable !== false}
            reason={config.status_reason}
            missingEnvVar={findUnsetEnvVar(config.warnings)}
          />
          <ProviderPanel
            key={`main-${revision}`}
            role="main"
            record={roles.main}
            presets={presets}
            revision={revision}
            onSave={handleSave}
            saveNotice={savedNotices.main}
            onClearNotice={() => clearNotice("main")}
          />
          <ProviderPanel
            key={`aux-${revision}`}
            role="aux"
            record={roles.aux}
            presets={presets}
            revision={revision}
            onSave={handleSave}
            saveNotice={savedNotices.aux}
            onClearNotice={() => clearNotice("aux")}
          />
          {visionOpen || roles.vision ? (
            <ProviderPanel
              key={`vision-${revision}`}
              role="vision"
              record={roles.vision}
              presets={presets}
              revision={revision}
              onSave={handleSave}
              onDeleteVision={handleDeleteVision}
              saveNotice={savedNotices.vision}
              onClearNotice={() => clearNotice("vision")}
            />
          ) : (
            <div className="flex items-center justify-between rounded-xl border p-4">
              <div>
                <h3 className="text-sm font-semibold">{t("roleVision")}</h3>
                <p className="text-xs text-muted-foreground">{t("roleVisionDesc")}</p>
              </div>
              <Button size="sm" variant="outline" onClick={() => setVisionOpen(true)}>
                {t("configureVision")}
              </Button>
            </div>
          )}
        </div>
      )}
    </SettingsPageFrame>
  );
}
