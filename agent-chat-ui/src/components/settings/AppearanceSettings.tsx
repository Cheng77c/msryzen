// 设置 → 外观：主题（带预览的三选一）、显示（缩放、语言）、桌面应用（托盘）。
// 每一项是「左边名称加说明、右边控件」的一行，行与行之间用分隔线，整组放进一张边框卡片。
"use client";

import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { useTheme, type ThemeSetting } from "@/lib/theme";

import { SettingsGroup, SettingsRow } from "./shared/rows";
import { DesktopBackgroundSettings } from "./DesktopBackgroundSettings";
import { LanguageSelect } from "./language-switch";
import { NotifySettings } from "./NotifySettings";
import { UiScaleSelect } from "./ui-scale";

/** 主题预览：一张迷你的「侧栏 + 对话」示意，颜色固定取各主题的令牌值，不随当前主题变。 */
function ThemePreview({ mode }: { mode: "light" | "dark" }) {
  const c =
    mode === "dark"
      ? { bg: "#212121", side: "#171717", line: "#474747", fg: "#ececec" }
      : { bg: "#ffffff", side: "#f9f9f9", line: "#d4d4d4", fg: "#0d0d0d" };
  return (
    <span
      aria-hidden
      className="flex h-14 w-full overflow-hidden rounded-md border border-line-strong"
      style={{ background: c.bg }}
    >
      <span className="w-1/4" style={{ background: c.side }} />
      <span className="flex flex-1 flex-col justify-center gap-1.5 px-2.5">
        <span className="h-1.5 w-3/4 rounded-full" style={{ background: c.line }} />
        <span className="h-1.5 w-1/2 rounded-full" style={{ background: c.line }} />
        <span className="mt-0.5 h-2 w-1/3 rounded-full" style={{ background: c.fg }} />
      </span>
    </span>
  );
}

function ThemeChoice() {
  const t = useT();
  const { setting, setSetting } = useTheme();
  const options: { id: ThemeSetting; label: string }[] = [
    { id: "system", label: t("settings.theme.system") },
    { id: "light", label: t("settings.theme.light") },
    { id: "dark", label: t("settings.theme.dark") },
  ];
  return (
    <div role="radiogroup" aria-label={t("settings.appearance.theme")} className="grid w-full max-w-md grid-cols-3 gap-3">
      {options.map((o) => (
        <button
          key={o.id}
          type="button"
          role="radio"
          aria-checked={setting === o.id}
          data-testid={`theme-${o.id}`}
          onClick={() => setSetting(o.id)}
          className={cn(
            "flex flex-col items-stretch gap-2 rounded-lg border p-2 text-[13px] text-foreground transition-colors outline-none hover:bg-hover focus-visible:ring-2 focus-visible:ring-ring",
            setting === o.id ? "border-foreground" : "border-line",
          )}
        >
          {o.id === "system" ? (
            <span aria-hidden className="relative block h-14 w-full">
              <span className="absolute inset-0"><ThemePreview mode="light" /></span>
              <span className="absolute inset-0" style={{ clipPath: "inset(0 0 0 50%)" }}><ThemePreview mode="dark" /></span>
            </span>
          ) : (
            <ThemePreview mode={o.id} />
          )}
          <span className="text-center">{o.label}</span>
        </button>
      ))}
    </div>
  );
}

export function AppearanceSettings() {
  const t = useT();
  return (
    <div className="flex min-h-0 flex-1 flex-col gap-6 overflow-y-auto">
      <SettingsGroup title={t("settings.appearance.theme")}>
        <div className="flex flex-col gap-3 px-4 py-3.5">
          <span className="text-xs text-fg-subtle">{t("settings.appearance.themeHint")}</span>
          <ThemeChoice />
        </div>
      </SettingsGroup>
      <SettingsGroup title={t("settings.appearance.display")}>
        <SettingsRow title={t("settings.uiScale")} hint={t("settings.appearance.uiScaleHint")}>
          <UiScaleSelect inRow />
        </SettingsRow>
        <SettingsRow title={t("lang.label")} hint={t("settings.appearance.languageHint")}>
          <LanguageSelect inRow />
        </SettingsRow>
      </SettingsGroup>
      <NotifySettings />
      <DesktopBackgroundSettings groupTitle={t("settings.appearance.desktop")} />
    </div>
  );
}
