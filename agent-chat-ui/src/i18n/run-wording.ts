/**
 * 运行状态措辞（失败摘要、运行标签、状态悬停、AutoSearch 状态词）。单独成片，理由同
 * `workbench-tabs.ts`：避开主词典的并行改动，集成时折进 `zh.ts` / `en.ts`。
 *
 * 文案规则：书面，不用「你」和语气词，不显示 node_id。占位写法与主词典一致：`{name}`。
 */
"use client";

import { interpolate, useLang } from "./index";

const zh = {
  "run.code.NON_ZERO_EXIT": "退出码非零",
  "run.code.INPUT_UNREADABLE": "输入不可读",
  "run.code.TIMEOUT": "运行超时",
  "run.code.RUN_TIMEOUT": "运行超时",
  "run.code.OUTPUT_VALIDATION": "输出校验未通过",
  "run.code.OUTPUT_VALIDATION_FAILED": "输出校验未通过",
  "run.code.RESOURCE_LIMIT_EXCEEDED": "超出资源限制",
  "run.code.SUBMIT_FAILED": "提交失败",
  "run.code.STAGING_FAILED": "输入准备失败",
  "run.code.CANCELLED": "已取消",
  "run.code.EXECUTION_ERROR": "执行出错",
  "run.code.LOST": "运行记录丢失",
  "run.code.FAILED": "运行失败",

  "run.reason": "{label}（{words}）",
  "run.failHead": "第 {n} 次运行失败",
  "run.failHeadNoIndex": "运行失败",
  "run.failStep": "失败于「{label}」",
  "run.failStepReason": "失败于「{label}」：{reason}",
  "run.failMore": "{line}，等 {n} 步失败",

  "run.item.head": "第 {n} 次",
  "run.item.done": "完成 {done}/{total}",
  "run.item.doneNoTotal": "完成",
  "run.item.failedAt": "失败于「{label}」",
  "run.item.failed": "失败",
  "run.item.running": "运行中 {done}/{total}",
  "run.item.runningNoTotal": "运行中",
  "run.item.cancelled": "已取消",
  "run.item.interrupted": "已中断",
  "run.item.notRun": "未运行",

  "run.hover.completed": "最近一次运行已完成 · {clock}",
  "run.hover.completedNoClock": "最近一次运行已完成",

  "run.sweep.CREATED": "已创建",
  "run.sweep.RUNNING": "运行中",
  "run.sweep.PAUSED": "已暂停",
  "run.sweep.AWAITING_APPROVAL": "待批准",
  "run.sweep.FALLBACK_TAKEN": "已回退",
  "run.sweep.INTERRUPTED": "已中断",
  "run.sweep.COMPLETED": "已完成",
  "run.sweep.ABORTED": "已中止",
} as const;

export type RunWordingKey = keyof typeof zh;

const en: Record<RunWordingKey, string> = {
  "run.code.NON_ZERO_EXIT": "Non-zero exit code",
  "run.code.INPUT_UNREADABLE": "Input unreadable",
  "run.code.TIMEOUT": "Timed out",
  "run.code.RUN_TIMEOUT": "Timed out",
  "run.code.OUTPUT_VALIDATION": "Output check failed",
  "run.code.OUTPUT_VALIDATION_FAILED": "Output check failed",
  "run.code.RESOURCE_LIMIT_EXCEEDED": "Resource limit exceeded",
  "run.code.SUBMIT_FAILED": "Submission failed",
  "run.code.STAGING_FAILED": "Input staging failed",
  "run.code.CANCELLED": "Cancelled",
  "run.code.EXECUTION_ERROR": "Execution error",
  "run.code.LOST": "Run record lost",
  "run.code.FAILED": "Run failed",

  "run.reason": "{label} ({words})",
  "run.failHead": "Run {n} failed",
  "run.failHeadNoIndex": "Run failed",
  "run.failStep": "failed at “{label}”",
  "run.failStepReason": "failed at “{label}”: {reason}",
  "run.failMore": "{line}, and {n} steps failed in all",

  "run.item.head": "Run {n}",
  "run.item.done": "completed {done}/{total}",
  "run.item.doneNoTotal": "completed",
  "run.item.failedAt": "failed at “{label}”",
  "run.item.failed": "failed",
  "run.item.running": "running {done}/{total}",
  "run.item.runningNoTotal": "running",
  "run.item.cancelled": "cancelled",
  "run.item.interrupted": "interrupted",
  "run.item.notRun": "not run",

  "run.hover.completed": "Latest run completed · {clock}",
  "run.hover.completedNoClock": "Latest run completed",

  "run.sweep.CREATED": "Created",
  "run.sweep.RUNNING": "Running",
  "run.sweep.PAUSED": "Paused",
  "run.sweep.AWAITING_APPROVAL": "Awaiting approval",
  "run.sweep.FALLBACK_TAKEN": "Fell back",
  "run.sweep.INTERRUPTED": "Interrupted",
  "run.sweep.COMPLETED": "Completed",
  "run.sweep.ABORTED": "Aborted",
};

export type RunT = (key: RunWordingKey, params?: Record<string, string | number>) => string;

/** The Chinese wording: the default of the pure helpers in `lib/run-summary.ts` and `lib/thread-outcomes.ts`. */
export const zhRunT: RunT = (key, params) => interpolate(zh[key], params);
export const enRunT: RunT = (key, params) => interpolate(en[key], params);

/** True when the table has a word for the key (used for open vocabularies such as error codes). */
export const hasRunWord = (key: string): key is RunWordingKey => key in zh;

export function useRunT(): RunT {
  const { lang } = useLang();
  return lang === "en" ? enRunT : zhRunT;
}
