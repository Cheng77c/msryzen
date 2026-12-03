/**
 * D116 新增的界面文案，**暂放**在这里。
 *
 * 缘由与 `settings-shell.ts` / `settings-skills.ts` 一字不差：`drift.test.ts`
 * 禁止 `src/**` 出现中文界面字面量，而 `TranslationKey = keyof typeof zh`——一个
 * 不在主词典里的键连 `tsc` 都过不去；但主词典 `zh.ts` / `en.ts` 归集成负责人串行
 * 修改，本轨道不碰。于是新键先住在这个只属于本轨道的文件里：`drift.test.ts` 的
 * `skipped()` 对 `i18n/` 前缀整目录放行，而「临时词典的 zh 与 en 也必须键集合
 * 相等」那一条按文本解析、会自动把这份文件盯上。
 *
 * 集成时把下面两张表折进 `zh.ts` / `en.ts`、把 `useToolAvailabilityT()` 换回
 * `useT()`、删掉本文件即可——键名已按主词典的命名习惯取好。
 *
 * 文案约定：**「无法确认」与「找不到」必须是两句不同的话**。这正是 D116 的内容：
 * 包把 `default_binary` 声明成 `/bin/bash`，真程序藏在参数里，检查器看到的是
 * 永远存在的 shell。此时说「当前环境找不到程序」是错的——程序没丢，是检查看不见它，
 * 而这两句话把人引向完全不同的排查方向。文案里也不出现 `verified` 这类内部字段名。
 */
"use client";

import { useLang } from "./index";

const zh = {
  "tools.status.unverified": "依赖未确认",
  "tools.filter.unverified": "依赖未确认",
  "pack.env.unverified": "依赖无法确认：{reasons}",
  "approval.toolpack.envUnverified": "环境依赖：未确认",
  "approval.toolpack.envUnverifiedNote": "批准注册不代表环境检查通过。",
  // 与上面那组是两个维度：上面说「依赖看不看得见」，这两条说「行为有没有被
  // 真跑验证过」。一个包可以依赖齐备却从未跑过示例。
  "tools.status.unproven": "未经验证",
  "tools.filter.unproven": "未经验证",
  // 「没有记录」与「读不到记录」是不同的事实，照本文件既有约定分成两句话。
  "tools.status.unprovenUnknown": "验证状态未知",
};

const en = {
  "tools.status.unverified": "Unconfirmed",
  "tools.filter.unverified": "Unconfirmed",
  "pack.env.unverified": "Dependencies could not be confirmed: {reasons}",
  "approval.toolpack.envUnverified": "Environment: unconfirmed",
  "approval.toolpack.envUnverifiedNote":
    "Approving registration does not mean the environment check passed.",
  "tools.status.unproven": "Unproven",
  "tools.filter.unproven": "Unproven",
  "tools.status.unprovenUnknown": "Verification unknown",
};

export type ToolAvailabilityKey = keyof typeof zh;

/** `{name}` 占位替换。主词典 `interpolate()` 的子集——本轨道没有复数形。 */
function fill(text: string, params?: Record<string, string | number>): string {
  if (!params) return text;
  return text.replace(/\{(\w+)\}/g, (whole, key: string) =>
    key in params ? String(params[key]) : whole,
  );
}

/** 用法与 `useT()` 一致，只是认的是上面这张表。 */
export function useToolAvailabilityT(): (
  key: ToolAvailabilityKey,
  params?: Record<string, string | number>,
) => string {
  const { lang } = useLang();
  return (key, params) => fill(lang === "en" ? en[key] : zh[key], params);
}
