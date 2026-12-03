/**
 * settings-skills 轨道新增的界面文案，**暂放**在这里。
 *
 * 缘由与 `settings-shell.ts` 一字不差：`drift.test.ts` 禁止 `src/**` 出现中文
 * 界面字面量，而 `TranslationKey = keyof typeof zh`——一个不在主词典里的键连
 * `tsc` 都过不去；但主词典 `zh.ts` / `en.ts` 归集成负责人串行修改，本轨道不碰。
 * 于是新键先住在这个只属于本轨道的文件里：`drift.test.ts` 的 `skipped()` 对
 * `i18n/` 前缀整目录放行，主词典两个导出的键集合相等断言也不受影响。
 *
 * 集成时把下面两张表折进 `zh.ts` / `en.ts`、把 `useSettingsSkillsT()` 换回
 * `useT()`、删掉本文件即可——键名已按主词典的命名习惯取好。
 *
 * 文案约定（设计稿 §3.7 与本轨道卡）：不出现 skill / scope / implicit 这类内部
 * 词；「agent」沿用主词典既有叫法（`chat.needWorkspaceHint` 就是这么写的），不
 * 另起一个名字。
 */
"use client";

import { useLang } from "./index";

const zh = {
  "settings.nav.skills": "技能",

  "skills.title": "技能",
  "skills.counts": "共 {total} 项",
  "skills.countsInvalid": "{n} 项无法载入",
  "skills.loading": "正在载入…",
  "skills.empty": "尚无技能资料。技能资料随产品内置。",
  "skills.unavailable": "技能资料暂时无法读取。",

  "skills.column.name": "名称",
  "skills.column.purpose": "用途",
  "skills.column.origin": "来源",
  "skills.column.status": "状态",

  "skills.origin.seed": "内置",
  "skills.origin.global": "已添加",
  "skills.origin.workspace": "本项目",

  "skills.status.available": "可用",
  "skills.status.invalid": "无法载入",
  "skills.status.onRequest": "仅在指定时使用",
  "skills.status.nonconforming": "格式不规范",

  "skills.detail.back": "返回列表",
  "skills.detail.note": "本页仅供查阅：技能资料随产品发布，运行中不会被改写。",
  "skills.detail.compatibility": "适用环境",
  "skills.detail.sources": "资料来源",
  "skills.detail.lastUpdated": "最近更新",
  "skills.detail.problems": "格式提示",
  "skills.detail.content": "内容",
  "skills.detail.unavailable": "无法读取这项技能资料。",
} as const;

export type SettingsSkillsKey = keyof typeof zh;

const en: Record<SettingsSkillsKey, string> = {
  "settings.nav.skills": "Skills",

  "skills.title": "Skills",
  "skills.counts": "{total} in total",
  "skills.countsInvalid": "{n} failed to load",
  "skills.loading": "Loading…",
  "skills.empty": "No material yet. It ships with the product.",
  "skills.unavailable": "This material cannot be read right now.",

  "skills.column.name": "Name",
  "skills.column.purpose": "Purpose",
  "skills.column.origin": "Origin",
  "skills.column.status": "Status",

  "skills.origin.seed": "Built-in",
  "skills.origin.global": "Added",
  "skills.origin.workspace": "This project",

  "skills.status.available": "Available",
  "skills.status.invalid": "Failed to load",
  "skills.status.onRequest": "On request only",
  "skills.status.nonconforming": "Format issues",

  "skills.detail.back": "Back to list",
  "skills.detail.note":
    "Read-only: this material ships with the product and is not changed at runtime.",
  "skills.detail.compatibility": "Environment",
  "skills.detail.sources": "Sources",
  "skills.detail.lastUpdated": "Last updated",
  "skills.detail.problems": "Format notes",
  "skills.detail.content": "Content",
  "skills.detail.unavailable": "This material cannot be read.",
};

/** `{name}` 占位替换。主词典 `interpolate()` 的子集——本轨道没有复数形。 */
function fill(text: string, params?: Record<string, string | number>): string {
  if (!params) return text;
  return text.replace(/\{(\w+)\}/g, (whole, key: string) =>
    key in params ? String(params[key]) : whole,
  );
}

/** 用法与 `useT()` 一致，只是认的是上面这张表。 */
export function useSettingsSkillsT(): (
  key: SettingsSkillsKey,
  params?: Record<string, string | number>,
) => string {
  const { lang } = useLang();
  return (key, params) => fill(lang === "en" ? en[key] : zh[key], params);
}
