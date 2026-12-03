/**
 * Copy slice for demo queue and slot-wait notices.
 *
 * Kept separate from zh.ts/en.ts so the main dictionaries stay within baseline size limits.
 */
"use client";

import { interpolate, useLang } from "./index";

const zh = {
  "demo.queuedDetail":
    "服务器繁忙：其他审稿人的任务正在运行（最多同时 {limit} 个），前面还有 {count} 个。轮到时会自动开始，可保持页面打开，也可稍后回来，会话会出现在侧边栏。",
  "demo.queuedFollowup":
    "服务器繁忙：其他审稿人的任务正在运行（最多同时 {limit} 个），前面还有 {count} 个。有空位时会自动发送你的消息，请保持页面打开。",
  "demo.runPending":
    "服务器繁忙：运行名额都被其他任务占用。你的请求已排队，有空位时会自动开始。",
} as const;

export type DemoQueueKey = keyof typeof zh;

const en: Record<DemoQueueKey, string> = {
  "demo.queuedDetail":
    "Server busy: other reviewers' tasks are running (up to {limit} at a time). {count} ahead of you. Your run will start automatically — you can keep this page open or come back later; it will appear in the sidebar.",
  "demo.queuedFollowup":
    "Server busy: other reviewers' tasks are running (up to {limit} at a time). {count} ahead of you. Your message will be sent automatically when a slot opens — please keep this page open.",
  "demo.runPending":
    "Server busy: all task slots are in use by other tasks. Your request is queued and will start automatically when a slot opens.",
};

export type DemoQueueT = (
  key: DemoQueueKey,
  params?: Record<string, string | number>,
) => string;

/** Scoped translator for demo queue notices, matching `useT()`. */
export function useDemoQueueT(): DemoQueueT {
  const { lang } = useLang();
  const table: Record<DemoQueueKey, string> = lang === "en" ? en : zh;
  return (key, params) => interpolate(table[key], params);
}
