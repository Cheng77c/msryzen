// 设置 → 外观：桌面外壳的「托盘常驻」两个开关。浏览器里访问（没有 window.desktop）或旧版外壳
// （没有 getShellSettings）时整块不渲染。
"use client";

import { useEffect, useState } from "react";

import { SettingsGroup } from "./shared/rows";
import { useDesktopTrayT } from "@/i18n/desktop-tray";
import { getDesktopShell, type ShellSettings } from "@/lib/desktop-shell";

export function DesktopBackgroundSettings({ groupTitle }: { groupTitle?: string }) {
  const t = useDesktopTrayT();
  const shell = getDesktopShell();
  const supported = !!shell?.getShellSettings && !!shell.setShellSettings;
  const [settings, setSettings] = useState<ShellSettings | null>(null);

  useEffect(() => {
    if (!supported) return;
    let alive = true;
    shell!.getShellSettings!().then(
      (s) => alive && setSettings(s),
      () => {},
    );
    return () => {
      alive = false;
    };
  }, [supported, shell]);

  if (!supported || !settings) return null;

  const update = (patch: Partial<ShellSettings>) => {
    setSettings({ ...settings, ...patch });
    shell!.setShellSettings!(patch).then(setSettings, () => setSettings(settings));
  };

  return (
    <div data-testid="desktop-background-settings">
      <SettingsGroup title={groupTitle ?? ""}>
      <label className="flex items-start gap-3 px-4 py-3.5">
        <input
          type="checkbox"
          data-testid="keep-in-background"
          className="mt-0.5 h-4 w-4"
          checked={settings.keepInBackground}
          onChange={(e) => update({ keepInBackground: e.target.checked })}
        />
        <span className="flex flex-col gap-0.5">
          <span className="text-[13px] font-medium text-foreground">{t("desktop.keepInBackground")}</span>
          <span className="text-xs text-fg-subtle">{t("desktop.keepInBackground.hint")}</span>
        </span>
      </label>
      <label className="flex items-start gap-3 px-4 py-3.5">
        <input
          type="checkbox"
          data-testid="start-at-login"
          className="mt-0.5 h-4 w-4"
          checked={settings.startAtLogin}
          disabled={!settings.keepInBackground}
          onChange={(e) => update({ startAtLogin: e.target.checked })}
        />
        <span className="flex flex-col gap-0.5">
          <span className="text-[13px] font-medium text-foreground">{t("desktop.startAtLogin")}</span>
          <span className="text-xs text-fg-subtle">{t("desktop.startAtLogin.hint")}</span>
        </span>
      </label>
      </SettingsGroup>
    </div>
  );
}
