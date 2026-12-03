// 设置 → 权限：项目外读取两档（直接放行 / 首次访问某目录时询问）。全局生效，
// 后端下一次工具调用即按新值判定，进行中的对话也一样。
"use client";

import { useEffect, useState } from "react";

import { usePermissionsT } from "@/i18n/permissions";
import {
  OUTSIDE_READ_CHOICES,
  fetchPermissionSettings,
  saveOutsideRead,
  type OutsideRead,
} from "@/lib/permissions/api";
import { cn } from "@/lib/utils";

import { SettingsPageFrame } from "./shared";
import { SettingsGroup, SettingsRow } from "./shared/rows";

export function PermissionsSettings() {
  const t = usePermissionsT();
  const [value, setValue] = useState<OutsideRead | null>(null);
  const [error, setError] = useState<"load" | "save" | null>(null);

  useEffect(() => {
    let alive = true;
    fetchPermissionSettings()
      .then((s) => alive && setValue(s.outside_read))
      .catch(() => alive && setError("load"));
    return () => {
      alive = false;
    };
  }, []);

  const choose = (next: OutsideRead) => {
    if (next === value) return;
    const previous = value;
    setValue(next);
    setError(null);
    saveOutsideRead(next)
      .then((s) => setValue(s.outside_read))
      .catch(() => {
        setValue(previous);
        setError("save");
      });
  };

  return (
    <SettingsPageFrame title={t("settings.nav.permissions")}>
      <div className="flex min-h-0 flex-1 flex-col gap-6 overflow-y-auto">
        <SettingsGroup title={t("settings.permissions.group")}>
          <SettingsRow
            title={t("settings.permissions.outsideRead")}
            hint={t("settings.permissions.outsideReadHint")}
          >
            <div
              role="radiogroup"
              aria-label={t("settings.permissions.outsideRead")}
              className="flex w-full flex-col gap-2"
            >
              {OUTSIDE_READ_CHOICES.map((id) => (
                <button
                  key={id}
                  type="button"
                  role="radio"
                  aria-checked={value === id}
                  disabled={value === null}
                  data-testid={`outside-read-${id}`}
                  onClick={() => choose(id)}
                  className={cn(
                    "flex flex-col items-start gap-0.5 rounded-lg border px-3 py-2 text-left text-[13px] text-foreground transition-colors outline-none hover:bg-hover focus-visible:ring-2 focus-visible:ring-ring disabled:opacity-60",
                    value === id ? "border-foreground" : "border-line",
                  )}
                >
                  <span className="font-medium">{t(`settings.permissions.outsideRead.${id}`)}</span>
                  <span className="text-xs text-fg-subtle">
                    {t(`settings.permissions.outsideRead.${id}Hint`)}
                  </span>
                </button>
              ))}
            </div>
          </SettingsRow>
        </SettingsGroup>
        {error && (
          <p role="alert" className="text-sm text-destructive">
            {t(error === "load" ? "settings.permissions.loadFailed" : "settings.permissions.saveFailed")}
          </p>
        )}
      </div>
    </SettingsPageFrame>
  );
}
