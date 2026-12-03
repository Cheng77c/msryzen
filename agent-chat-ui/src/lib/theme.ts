// 主题（浅色 / 深色 / 跟随系统）：设置存在本机浏览器里，生效时落成 `html[data-theme]`，
// 样式层只认这一个属性（globals.css 的深色令牌块）。首帧由 layout 里的内联脚本先套上，
// 避免深色用户每次打开先闪一下白底。
"use client";

import { useEffect, useSyncExternalStore } from "react";

export const THEME_STORAGE_KEY = "td.theme";

export type ThemeSetting = "system" | "light" | "dark";
export type ResolvedTheme = "light" | "dark";

export function isThemeSetting(value: unknown): value is ThemeSetting {
  return value === "system" || value === "light" || value === "dark";
}

export function resolveTheme(setting: ThemeSetting, systemDark: boolean): ResolvedTheme {
  return setting === "system" ? (systemDark ? "dark" : "light") : setting;
}

// 模块级一份状态：设置页与根组件都要读，各自持一份会互相覆盖（同界面缩放）。
let current: ThemeSetting = "system";
let loaded = false;
const listeners = new Set<() => void>();

function notify() {
  for (const l of listeners) l();
}

function subscribe(l: () => void): () => void {
  listeners.add(l);
  return () => {
    listeners.delete(l);
  };
}

/** 首帧一律按「跟随系统」渲染，挂载后再读存储，避免 hydration 不一致。 */
function loadOnce() {
  if (loaded || typeof window === "undefined") return;
  loaded = true;
  try {
    const raw = window.localStorage.getItem(THEME_STORAGE_KEY);
    if (isThemeSetting(raw)) {
      current = raw;
      notify();
    }
  } catch {
    // 隐私模式 / 禁用存储：留在跟随系统即可。
  }
}

export function setTheme(next: ThemeSetting) {
  current = next;
  try {
    window.localStorage.setItem(THEME_STORAGE_KEY, next);
  } catch {
    // 存不下就只在本次会话生效。
  }
  notify();
}

function systemPrefersDark(): boolean {
  return (
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-color-scheme: dark)").matches
  );
}

/** 把解析后的主题落到 `html` 上。 */
export function applyTheme(resolved: ResolvedTheme) {
  const root = document.documentElement;
  root.dataset.theme = resolved;
  root.style.colorScheme = resolved;
}

export function useTheme(): {
  setting: ThemeSetting;
  resolved: ResolvedTheme;
  setSetting: (next: ThemeSetting) => void;
} {
  const setting = useSyncExternalStore(subscribe, () => current, () => "system" as ThemeSetting);
  const systemDark = useSyncExternalStore(
    (cb) => {
      if (typeof window.matchMedia !== "function") return () => {};
      const mq = window.matchMedia("(prefers-color-scheme: dark)");
      mq.addEventListener("change", cb);
      return () => mq.removeEventListener("change", cb);
    },
    systemPrefersDark,
    () => false,
  );
  useEffect(loadOnce, []);
  const resolved = resolveTheme(setting, systemDark);
  // 幂等：多个使用者算出同一个值，谁先写都一样。
  useEffect(() => applyTheme(resolved), [resolved]);
  return { setting, resolved, setSetting: setTheme };
}

/** 内联在 <head> 里的首帧脚本：读存储 → 解析 → 套属性；任何一步失败都留在浅色。 */
export const THEME_BOOT_SCRIPT = `(function(){try{var s=localStorage.getItem(${JSON.stringify(
  THEME_STORAGE_KEY,
)});var d=s==='dark'||((s!=='light')&&window.matchMedia('(prefers-color-scheme: dark)').matches);var r=document.documentElement;r.dataset.theme=d?'dark':'light';r.style.colorScheme=d?'dark':'light';}catch(e){}})();`;
