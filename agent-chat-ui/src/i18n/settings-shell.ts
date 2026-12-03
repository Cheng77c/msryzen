/**
 * settings-shell 轨道新增的界面文案，**暂放**在这里。
 *
 * 为什么不直接加进 `zh.ts` / `en.ts`：轨道卡的文件归属表把那两个文件留给集成
 * 负责人串行修改（与 m10-b 并行时避让）。但本仓另有两条硬约束——`drift.test.ts`
 * 禁止 `src/**` 出现中文界面字面量，而 `TranslationKey` 就是 `keyof typeof zh`，
 * 用一个不在主词典里的键连 `tsc` 都过不去。两条合起来，使「新壳子要新文案」与
 * 「不碰主词典」互斥。
 *
 * 折中：新键先住在这个只属于本轨道的文件里。`drift.test.ts` 的 `skipped()` 对
 * `i18n/` 前缀整目录放行，主词典的两个导出与键集合相等断言都不受影响；新文件
 * 与他人的改动也不可能冲突。集成时把下面两条折进 `zh.ts` / `en.ts`，把引用改回
 * `useT()`，删掉本文件即可——键名已经按主词典的命名习惯取好。
 */
"use client";

import { useLang } from "./index";

const zh = {
  "settings.nav.appearance": "外观",
  "settings.nav.aria": "设置分区",
} as const;

export type SettingsShellKey = keyof typeof zh;

const en: Record<SettingsShellKey, string> = {
  "settings.nav.appearance": "Appearance",
  "settings.nav.aria": "Settings sections",
};

/** 用法与 `useT()` 一致，只是认的是上面这两个键。 */
export function useSettingsShellT(): (key: SettingsShellKey) => string {
  const { lang } = useLang();
  return (key) => (lang === "en" ? en[key] : zh[key]);
}
