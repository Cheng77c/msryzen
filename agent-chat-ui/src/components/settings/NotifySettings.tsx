// 设置 → 外观 → 通知：系统通知开关与「通知中显示对话标题」。浏览器经 Notification API（需权限），
// 桌面外壳经 desktop.notify（不需权限）；旧版外壳没有 notify，由主进程自己发通知，那里整块不渲染。
"use client";

import { useEffect, useState } from "react";

import { useActivityT } from "@/i18n/activity";
import { getDesktopShell } from "@/lib/desktop-shell";
import { useThreadActivity } from "@/providers/ThreadActivity";

import { SettingsGroup } from "./shared/rows";

type Support = "pending" | "shell" | "legacyShell" | "unsupported" | "ok";

export function NotifySettings() {
  const t = useActivityT();
  const { notify, setNotify } = useThreadActivity();
  const [support, setSupport] = useState<Support>("pending");
  const [denied, setDenied] = useState(false);
  useEffect(() => {
    const shell = getDesktopShell();
    if (shell) setSupport(shell.notify ? "shell" : "legacyShell");
    else if (typeof Notification === "undefined") setSupport("unsupported");
    else {
      setSupport("ok");
      setDenied(Notification.permission === "denied");
    }
  }, []);
  if (support === "pending" || support === "legacyShell") return null;

  return (
    <div data-testid="notify-settings">
      <SettingsGroup title={t("settings.notify.group")}>
        <label className="flex items-start gap-3 px-4 py-3.5">
          <input
            type="checkbox"
            data-testid="notify-system"
            className="mt-0.5 h-4 w-4"
            checked={notify.system}
            disabled={support === "unsupported" || (denied && !notify.system)}
            onChange={async (e) => {
              await setNotify({ system: e.target.checked });
              if (support === "ok" && typeof Notification !== "undefined") setDenied(Notification.permission === "denied");
            }}
          />
          <span className="flex flex-col gap-0.5">
            <span className="text-[13px] font-medium text-foreground">{t("settings.notify.system")}</span>
            <span className="text-xs text-fg-subtle">
              {support === "shell"
                ? t("settings.notify.systemHintShell")
                : support === "unsupported"
                ? t("settings.notify.unsupported")
                : denied
                  ? t("settings.notify.denied")
                  : t("settings.notify.systemHint")}
            </span>
          </span>
        </label>
        <label className="flex items-start gap-3 px-4 py-3.5">
          <input
            type="checkbox"
            data-testid="notify-show-title"
            className="mt-0.5 h-4 w-4"
            checked={notify.showTitle}
            disabled={!notify.system}
            onChange={(e) => void setNotify({ showTitle: e.target.checked })}
          />
          <span className="flex flex-col gap-0.5">
            <span className="text-[13px] font-medium text-foreground">{t("settings.notify.showTitle")}</span>
            <span className="text-xs text-fg-subtle">{t("settings.notify.showTitleHint")}</span>
          </span>
        </label>
      </SettingsGroup>
    </div>
  );
}
