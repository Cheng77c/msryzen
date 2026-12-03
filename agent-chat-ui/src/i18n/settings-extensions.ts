/**
 * settings-mcp 轨道新增的界面文案，**暂放**在这里。
 *
 * 缘由与 `settings-skills.ts` 一字不差：`drift.test.ts` 禁止 `src/**` 出现中文
 * 界面字面量，而 `TranslationKey = keyof typeof zh`——一个不在主词典里的键连
 * `tsc` 都过不去；但主词典 `zh.ts` / `en.ts` 归集成负责人串行修改，本轨道不碰。
 * 于是新键先住在这个只属于本轨道的文件里：`drift.test.ts` 的 `skipped()` 对
 * `i18n/` 前缀整目录放行，而「临时词典的 zh 与 en 也必须键集合相等」那一条会
 * 自动把这份文件也盯上。
 *
 * 集成时把下面两张表折进 `zh.ts` / `en.ts`、把 `useSettingsExtensionsT()` 换回
 * `useT()`、删掉本文件即可——键名已按主词典的命名习惯取好。
 *
 * 文案约定（设计稿 `settings-extensibility.md` §3.7）：界面上不出现
 * server / MCP / stdio / transport 这类协议词，一级导航叫「连接」而不是
 * 「MCP 服务器」；用户自己给连接取的名字可以显示，那是用户自己的词。
 */
"use client";

import { useLang } from "./index";

const zh = {
  "settings.nav.extensions": "连接",

  "extensions.title": "连接",
  "extensions.note":
    "本页用于查看连接状态、查看连接提供给模型的工具，以及启用或停用连接；连接的具体配置在配置文件中维护，不在本页编辑。",
  "extensions.counts": "共 {total} 项",
  "extensions.countsInvalid": "{n} 项无法使用",
  "extensions.loading": "正在载入…",
  "extensions.empty": "尚未配置任何连接。",
  "extensions.unavailable": "连接信息暂时无法读取。",

  "extensions.column.name": "名称",
  "extensions.column.status": "状态",
  "extensions.column.tools": "提供的工具",
  "extensions.column.enabled": "启用",

  "extensions.status.connected": "已连接",
  "extensions.status.configured": "未连接",
  "extensions.status.invalid": "无法使用",
  "extensions.status.disabled": "已停用",

  "extensions.probe": "测试连接",
  "extensions.probing": "正在测试连接…",
  "extensions.probeDone": "测试连接已完成。",
  "extensions.probeFailed": "测试连接未能完成：{error}",

  "extensions.tools.count": "{n} 项",
  "extensions.tools.none": "无",
  "extensions.tools.expandAria": "展开「{name}」提供的工具",
  "extensions.tools.collapseAria": "收起「{name}」提供的工具",
  "extensions.tools.heading": "提供给模型的工具",
  "extensions.tools.noSummary": "暂无说明",
  "extensions.tools.missing": "配置中列出、连接未提供：{names}",

  "extensions.risk.low": "低风险",
  "extensions.risk.medium": "中风险",
  "extensions.risk.high": "高风险",

  "extensions.invalid.file": "配置文件",
  "extensions.row.enableAria": "启用或停用「{name}」",
  "extensions.toast.enableFailed": "无法启用「{name}」：{error}",
  "extensions.toast.disableFailed": "无法停用「{name}」：{error}",
} as const;

export type SettingsExtensionsKey = keyof typeof zh;

const en: Record<SettingsExtensionsKey, string> = {
  "settings.nav.extensions": "Connections",

  "extensions.title": "Connections",
  "extensions.note":
    "This page shows the state of each connection and the tools it offers the model, and switches a connection on or off. The configuration itself is maintained in a file and is not edited here.",
  "extensions.counts": "{total} in total",
  "extensions.countsInvalid": "{n} unavailable",
  "extensions.loading": "Loading…",
  "extensions.empty": "No connection has been configured yet.",
  "extensions.unavailable": "Connection information cannot be read right now.",

  "extensions.column.name": "Name",
  "extensions.column.status": "Status",
  "extensions.column.tools": "Tools offered",
  "extensions.column.enabled": "Enabled",

  "extensions.status.connected": "Connected",
  "extensions.status.configured": "Not connected",
  "extensions.status.invalid": "Unavailable",
  "extensions.status.disabled": "Switched off",

  "extensions.probe": "Test connections",
  "extensions.probing": "Testing connections…",
  "extensions.probeDone": "The connection test has finished.",
  "extensions.probeFailed": "The connection test did not finish: {error}",

  "extensions.tools.count": "{n}",
  "extensions.tools.none": "None",
  "extensions.tools.expandAria": "Show the tools offered by “{name}”",
  "extensions.tools.collapseAria": "Hide the tools offered by “{name}”",
  "extensions.tools.heading": "Tools offered to the model",
  "extensions.tools.noSummary": "No description yet",
  "extensions.tools.missing": "Listed in the configuration, not offered: {names}",

  "extensions.risk.low": "Low risk",
  "extensions.risk.medium": "Medium risk",
  "extensions.risk.high": "High risk",

  "extensions.invalid.file": "Configuration file",
  "extensions.row.enableAria": "Switch “{name}” on or off",
  "extensions.toast.enableFailed": "“{name}” could not be switched on: {error}",
  "extensions.toast.disableFailed": "“{name}” could not be switched off: {error}",
};

/** `{name}` 占位替换。主词典 `interpolate()` 的子集——本轨道没有复数形。 */
function fill(text: string, params?: Record<string, string | number>): string {
  if (!params) return text;
  return text.replace(/\{(\w+)\}/g, (whole, key: string) =>
    key in params ? String(params[key]) : whole,
  );
}

/** 用法与 `useT()` 一致，只是认的是上面这张表。 */
export function useSettingsExtensionsT(): (
  key: SettingsExtensionsKey,
  params?: Record<string, string | number>,
) => string {
  const { lang } = useLang();
  return (key, params) => fill(lang === "en" ? en[key] : zh[key], params);
}
