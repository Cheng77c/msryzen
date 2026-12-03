/**
 * 桌面外壳「后台运行」两个开关的界面文案。与 settings-shell.ts 同一做法：新键暂放本文件
 * （`drift.test.ts` 对 `i18n/` 整目录放行），集成时可折进 zh.ts / en.ts。
 */
"use client";

import { useLang } from "./index";

const zh = {
  "desktop.keepInBackground": "关闭窗口时保留在后台运行",
  "desktop.keepInBackground.hint": "关闭窗口后应用继续在任务栏通知区域运行，分析任务不中断，再次打开无需等待。",
  "desktop.startAtLogin": "开机时在后台启动",
  "desktop.startAtLogin.hint": "登录 Windows 后自动在通知区域启动，不弹出窗口。需先开启上一项。",
} as const;

export type DesktopTrayKey = keyof typeof zh;

const en: Record<DesktopTrayKey, string> = {
  "desktop.keepInBackground": "Keep running in the background when the window is closed",
  "desktop.keepInBackground.hint": "The app stays in the notification area, running tasks continue and reopening is instant.",
  "desktop.startAtLogin": "Start in the background at sign-in",
  "desktop.startAtLogin.hint": "Starts hidden in the notification area after Windows sign-in. Requires the option above.",
};

export function useDesktopTrayT(): (key: DesktopTrayKey) => string {
  const { lang } = useLang();
  return (key) => (lang === "en" ? en[key] : zh[key]);
}
