/**
 * Attention card copy kept separate from main zh/en dictionaries to avoid baseline size-limit expansion.
 */
"use client";

import { interpolate, useLang } from "./index";

const zh = {
  "attention.badge": "需要处理",
  "attention.action.dismiss": "知道了",
  "attention.action.stop": "停止",
  "attention.incomplete": "目录扫描未完成，当前数据为已统计部分。",
  "attention.topFiles": "占用较大文件：",
  "attention.kind.repeated_call.title": "检测到重复操作",
  "attention.kind.repeated_call.body": "同一操作已连续产生相同结果 {value} 次（提醒阈值 {threshold} 次）。",
  "attention.kind.ping_pong.title": "检测到往返循环",
  "attention.kind.ping_pong.body": "近期步骤在两种操作之间交替往返 {value} 个循环（提醒阈值 {threshold} 个循环）。",
  "attention.kind.no_progress.title": "长时间未检测到新进展",
  "attention.kind.no_progress.body": "已连续 {value} 分钟未记录到新任务提交、状态变更或文件写入进展（提醒阈值 {threshold} 分钟）。",
  "attention.kind.long_segment.title": "单段运行时间较长",
  "attention.kind.long_segment.body": "当前执行段已持续运行 {value} 分钟（提醒阈值 {threshold} 分钟）。",
  "attention.kind.wake_idle.title": "唤醒后连续空转",
  "attention.kind.wake_idle.body": "当前请求已连续 {value} 次在后台唤醒后未提交新任务且以相同状态结束（提醒阈值 {threshold} 次）。",
  "attention.kind.token_heavy.title": "本轮请求 Token 用量较高",
  "attention.kind.token_heavy.body": "当前请求累计输入与输出共 {value} tokens（提醒阈值 {threshold} tokens）。",
  "attention.kind.context_pressure.title": "上下文反复压缩",
  "attention.kind.context_pressure.body": "当前执行段已触发深度上下文压缩 {value} 次（提醒阈值 {threshold} 次）。",
  "attention.kind.model_unavailable.title": "模型服务连续失败",
  "attention.kind.model_unavailable.body": "当前请求已连续 {value} 次因模型服务异常中断（提醒阈值 {threshold} 次）。",
  "attention.kind.step_limit.title": "达到单段步数上限",
  "attention.kind.step_limit.body": "当前执行段已达到平台步数上限并暂停，请检查结果后决定继续或停止。",
  "attention.kind.disk_scratch_over.title": "会话临时目录占用偏高",
  "attention.kind.disk_scratch_over.body": "会话临时目录（{scope}）已占用 {used}，超过提醒阈值 {limit}。可清理临时文件或删除闲置会话。",
  "attention.kind.disk_state_over.title": "会话状态目录占用偏高",
  "attention.kind.disk_state_over.body": "会话状态目录（{scope}）已占用 {used}，超过提醒阈值 {limit}。可删除不再需要的历史会话。",
  "attention.kind.disk_volume_low.title": "工作区磁盘可用空间不足",
  "attention.kind.disk_volume_low.body": "工作区所在磁盘当前剩余 {free}（总计 {total}），低于提醒阈值 {limit}。请清理磁盘空间或删除闲置会话。",
  "attention.kind.unknown.title": "运行异常提醒",
  "attention.kind.unknown.body": "当前会话触发了运行提醒，请检查状态后决定是否继续。",
} as const;

export type AttentionKey = keyof typeof zh;

const en: Record<AttentionKey, string> = {
  "attention.badge": "Needs attention",
  "attention.action.dismiss": "Dismiss",
  "attention.action.stop": "Stop",
  "attention.incomplete": "Directory scan did not finish; displayed totals are partial.",
  "attention.topFiles": "Largest files:",
  "attention.kind.repeated_call.title": "Repeated operation detected",
  "attention.kind.repeated_call.body": "The same operation produced the same outcome {value} times (threshold: {threshold}).",
  "attention.kind.ping_pong.title": "Alternating loop detected",
  "attention.kind.ping_pong.body": "Recent steps alternated between two operations for {value} cycles (threshold: {threshold}).",
  "attention.kind.no_progress.title": "No recent progress",
  "attention.kind.no_progress.body": "No new job submission, status change, or file write progress was recorded for {value} min (threshold: {threshold} min).",
  "attention.kind.long_segment.title": "Long execution segment",
  "attention.kind.long_segment.body": "The current execution segment has been running for {value} min (threshold: {threshold} min).",
  "attention.kind.wake_idle.title": "Idle wake cycles",
  "attention.kind.wake_idle.body": "The current request completed {value} consecutive background wakes with no new submissions and the same exit (threshold: {threshold}).",
  "attention.kind.token_heavy.title": "High token usage",
  "attention.kind.token_heavy.body": "Total input and output usage for this request reached {value} tokens (threshold: {threshold} tokens).",
  "attention.kind.context_pressure.title": "Repeated context compaction",
  "attention.kind.context_pressure.body": "Deep context compaction ran {value} times in the current segment (threshold: {threshold}).",
  "attention.kind.model_unavailable.title": "Consecutive model failures",
  "attention.kind.model_unavailable.body": "The current request failed {value} consecutive times due to model service errors (threshold: {threshold}).",
  "attention.kind.step_limit.title": "Step limit reached",
  "attention.kind.step_limit.body": "The current execution segment reached the platform step limit and paused.",
  "attention.kind.disk_scratch_over.title": "High scratch directory usage",
  "attention.kind.disk_scratch_over.body": "The session scratch directory ({scope}) is using {used}, above the {limit} threshold. Remove temporary files or delete unused conversations.",
  "attention.kind.disk_state_over.title": "High session state usage",
  "attention.kind.disk_state_over.body": "The session state directory ({scope}) is using {used}, above the {limit} threshold. Delete unused conversations to free space.",
  "attention.kind.disk_volume_low.title": "Low workspace disk space",
  "attention.kind.disk_volume_low.body": "The workspace volume has {free} free out of {total}, below the {limit} threshold. Free disk space or delete unused conversations.",
  "attention.kind.unknown.title": "Run attention notice",
  "attention.kind.unknown.body": "This conversation triggered an attention notice. Review the status before continuing.",
};

export type AttentionT = (key: AttentionKey, params?: Record<string, string | number>) => string;

export const useAttentionT = (): AttentionT => {
  const { lang } = useLang();
  return (key, params) => interpolate((lang === "en" ? en : zh)[key], params);
};

export const attentionDictionaries = { zh, en };
