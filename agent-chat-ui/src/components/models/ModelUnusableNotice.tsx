"use client";

import { useModelStatus } from "@/components/settings/model-status-context";
import { useModelsT } from "@/i18n/models";
import { useEngineReady } from "@/lib/engine-ready";

export function ModelUnusableNotice() {
  const t = useModelsT();
  const { engine } = useEngineReady();
  const { checked, usable, firstRunOpen } = useModelStatus();

  if (engine !== "ready" || !checked || usable || firstRunOpen) return null;

  return (
    <div
      role="status"
      data-testid="composer-model-unusable-notice"
      className="border-b border-line px-5 py-2.5 text-sm text-danger"
    >
      {t("composerUnusableNotice")}
    </div>
  );
}
