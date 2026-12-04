/**
 * Dictionary slice for multi-graph run plans on approval cards and fact
 * coverage / decoy status fields in FactsSection.
 *
 * Placeholder syntax matches the main dictionary: `{name}`, with English
 * plurals `{name|one|other}`.
 */
"use client";

import { useCallback } from "react";

import { interpolate, useLang } from "./index";

const zh = {
  "compare.colon": "：",
  "compare.listSep": "、",
  "compare.plan.title": "各图的运行计划",
  "compare.plan.head": "{title}（{count} 步）",
  "compare.plan.implicit": "自动接入的输入",
  "compare.plan.warnings": "提示",
  "facts.coverage.partial": "只统计了部分内容：{why}",
  "facts.coverage.files": "已读 {read} / {considered} 个文件",
  "facts.coverage.rows": "已读 {rows} 行",
  "facts.coverage.why.truncated_input": "输入被截断",
  "facts.coverage.why.unreadable": "有文件无法读取（{detail}）",
  "facts.coverage.why.missing_column": "有文件缺少所需的列（{detail}）",
  "facts.coverage.code": "原码 {code}",
  "facts.coverage.annot": "（{items}）",
  "facts.decoyStatus": "decoy 判定",
  "facts.decoyStatus.not_in_product": "产物内不含 decoy，只给目标行数",
  "facts.decoyStatus.none_found": "已声明判定方式，但没有读到 decoy 行",
  "facts.decoyStatus.undeclared": "未声明 decoy 判定方式，不区分目标与 decoy",
  "facts.decoyStatus.present": "含 decoy",
} as const;

export type CompareKey = keyof typeof zh;

const en: Record<CompareKey, string> = {
  "compare.colon": ": ",
  "compare.listSep": ", ",
  "compare.plan.title": "Run plan of each graph",
  "compare.plan.head": "{title} ({count} {count|step|steps})",
  "compare.plan.implicit": "Inputs wired automatically",
  "compare.plan.warnings": "Notes",
  "facts.coverage.partial": "Only part was counted: {why}",
  "facts.coverage.files": "{read} of {considered} files read",
  "facts.coverage.rows": "{rows} rows read",
  "facts.coverage.why.truncated_input": "input truncated",
  "facts.coverage.why.unreadable": "a file could not be read ({detail})",
  "facts.coverage.why.missing_column": "a file lacks a required column ({detail})",
  "facts.coverage.code": "code {code}",
  "facts.coverage.annot": " ({items})",
  "facts.decoyStatus": "Decoy handling",
  "facts.decoyStatus.not_in_product": "The product holds no decoy rows; only target rows are counted",
  "facts.decoyStatus.none_found": "A rule is declared but no decoy row was read",
  "facts.decoyStatus.undeclared": "No decoy rule declared; target and decoy are not told apart",
  "facts.decoyStatus.present": "Contains decoy rows",
};

export type CompareT = (key: CompareKey, params?: Record<string, string | number>) => string;

export function useCompareT(): CompareT {
  const { lang } = useLang();
  const table: Record<CompareKey, string> = lang === "en" ? en : zh;
  // Stable per language, so a dependent memo is not rebuilt on every render.
  return useCallback((key, params) => interpolate(table[key], params), [table]);
}

/** A label for a code the dictionary may not know: the entry if there is one, else the code. */
export function useCompareCode(): (prefix: string, code: string) => string {
  const { lang } = useLang();
  const table = (lang === "en" ? en : zh) as Record<string, string>;
  return (prefix, code) => table[`${prefix}.${code}`] ?? code;
}

export const compareZh = zh;
export const compareEn = en;
