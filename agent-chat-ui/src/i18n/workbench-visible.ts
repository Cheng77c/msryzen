/**
 * 工作台「让失败看得见」（P0-9）的文案分片：失败原因、分片聚合、状态词、
 * 状态过期与图文档读写失败的提示。独立成文件，理由同 node-detail.ts：避开同时改
 * zh.ts / en.ts 的轨道；`drift.test.ts` 对 `i18n/` 目录整体放行。
 *
 * 占位写法与主词典一致：`{name}`，英文复数 `{name|one|other}`（中文不写）。
 */
"use client";

import { useCallback } from "react";

import { interpolate, useLang, type Lang } from "./index";

const zh = {
  // 后端节点状态（NodeStatus 全集 + SUBMIT_FAILED）
  "wbv.status.draft": "草稿",
  "wbv.status.dataset": "数据集",
  "wbv.status.queued": "排队中",
  "wbv.status.waitingResource": "等待资源",
  "wbv.status.running": "运行中",
  "wbv.status.stopping": "正在停止",
  "wbv.status.done": "已完成",
  "wbv.status.failed": "失败",
  "wbv.status.submitFailed": "提交失败",
  "wbv.status.cancelled": "已取消",
  "wbv.status.interrupted": "已中断",
  "wbv.status.needsDecision": "待决策",
  "wbv.status.skipped": "未执行",
  "wbv.status.partial": "部分完成",
  "wbv.status.unknown": "未知状态（{status}）",

  // 分片
  "wbv.shards.progress": "{label} · {done}/{total}",
  "wbv.shards.failedOf": "{label} · {failed}/{total}",
  "wbv.shards.title": "共 {total} 个分片：完成 {done}，失败 {failed}，进行中 {live}",

  // 失败原因
  "wbv.error.title": "失败原因",
  "wbv.error.titleSkipped": "未执行原因",
  "wbv.error.code": "错误码",
  "wbv.error.shard": "分片 {shard}",
  "wbv.error.expand": "展开全文",
  "wbv.error.collapse": "收起",
  "wbv.error.copy": "复制",
  "wbv.error.copied": "已复制",
  "wbv.error.none": "后端没有记录失败原因，请查看日志。",

  // 状态轮询
  "wbv.stale.badge": "状态可能过期",
  "wbv.stale.title": "与后端的连接暂时中断，画面显示的是最近一次读到的状态。",

  // 流程文档读写
  "wbv.sync.loadFailed": "读取流程文档失败，已暂停保存，以免把服务端已有的内容覆盖掉。",
  "wbv.sync.retryLoad": "重新读取",
  "wbv.sync.saveFailed": "保存失败，最近的修改尚未写入服务端。",
  "wbv.sync.retrySave": "重新保存",
} as const;

export type VisibleKey = keyof typeof zh;

const en: Record<VisibleKey, string> = {
  "wbv.status.draft": "Draft",
  "wbv.status.dataset": "Dataset",
  "wbv.status.queued": "Queued",
  "wbv.status.waitingResource": "Waiting for resources",
  "wbv.status.running": "Running",
  "wbv.status.stopping": "Stopping",
  "wbv.status.done": "Completed",
  "wbv.status.failed": "Failed",
  "wbv.status.submitFailed": "Submit failed",
  "wbv.status.cancelled": "Cancelled",
  "wbv.status.interrupted": "Interrupted",
  "wbv.status.needsDecision": "Waiting for a decision",
  "wbv.status.skipped": "Not run",
  "wbv.status.partial": "Partly completed",
  "wbv.status.unknown": "Unknown status ({status})",

  "wbv.shards.progress": "{label} · {done}/{total}",
  "wbv.shards.failedOf": "{label} · {failed}/{total}",
  "wbv.shards.title": "{total} shards: {done} done, {failed} failed, {live} in progress",

  "wbv.error.title": "Why it failed",
  "wbv.error.titleSkipped": "Why it did not run",
  "wbv.error.code": "Error code",
  "wbv.error.shard": "Shard {shard}",
  "wbv.error.expand": "Show all",
  "wbv.error.collapse": "Collapse",
  "wbv.error.copy": "Copy",
  "wbv.error.copied": "Copied",
  "wbv.error.none": "The backend recorded no failure reason. See the log.",

  "wbv.stale.badge": "Status may be out of date",
  "wbv.stale.title": "The connection to the backend was interrupted; what is shown is the last status read.",

  "wbv.sync.loadFailed": "Could not read the graph document. Saving is paused so the server's copy is not overwritten.",
  "wbv.sync.retryLoad": "Read again",
  "wbv.sync.saveFailed": "Saving failed; your latest changes have not reached the server.",
  "wbv.sync.retrySave": "Save again",
};

export type VisibleT = (
  key: VisibleKey,
  params?: Record<string, string | number>,
) => string;

export function useVisibleT(): VisibleT {
  const { lang } = useLang();
  return useCallback<VisibleT>(
    (key, params) => interpolate((lang === "en" ? en : zh)[key], params),
    [lang],
  );
}

/** For a React root outside the language context (the canvas card). */
export function translateVisible(
  lang: Lang,
  key: VisibleKey,
  params?: Record<string, string | number>,
): string {
  return interpolate((lang === "en" ? en : zh)[key], params);
}

export const visibleZh = zh;
export const visibleEn = en;
