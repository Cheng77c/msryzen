/**
 * 会话名：侧栏、对话区顶部、浏览器标签页与通知读同一个标题（设计稿 tab-session-naming-a §4.2–4.3）。
 *
 * 优先级 user > model > fallback > 首行截取。`title` / `title_by` 存在线程元数据里，
 * 没有或来源不明时退回第一条用户可见消息的首行前 60 个字。改名与重新生成成功后把结果写进下面的
 * 共享表，各处立即读到新名，不必等列表刷新。
 */
import { useSyncExternalStore } from "react";

import { resolveBrowserApiBase } from "@/lib/backend-url";

export type TitleBy = "user" | "model" | "fallback";
export interface StoredTitle {
  title: string;
  title_by: TitleBy;
}

/** 退回规则：首行前 60 个字（侧栏与对话区共用）。 */
export const FALLBACK_MAX = 60;
/** 改名的长度范围（字符）。 */
export const RENAME_MAX = 80;

/** 文字的首行（去首尾空白），截到 60 个字。 */
export function firstLineTitle(text: string): string {
  const first = text.split(/\r?\n/).map((l) => l.trim()).find((l) => l.length > 0) ?? "";
  return [...first].slice(0, FALLBACK_MAX).join("");
}

/** 从线程元数据（或带这两个字段的对象）读已存的标题；`title_by` 不是 user / model / fallback 时不算。 */
export function readStoredTitle(src: unknown): StoredTitle | null {
  if (!src || typeof src !== "object") return null;
  const r = src as Record<string, unknown>;
  const title = typeof r.title === "string" ? r.title.trim() : "";
  const by = r.title_by;
  if (!title || (by !== "user" && by !== "model" && by !== "fallback")) return null;
  return { title, title_by: by };
}

/** user > model > fallback > 首行截取。 */
export function pickTitle(
  stored: ReadonlyArray<StoredTitle | null | undefined>,
  firstText: string,
): string {
  const found = stored.filter((s): s is StoredTitle => !!s);
  const best = found.find((s) => s.title_by === "user") ?? found.find((s) => s.title_by === "model")
    ?? found.find((s) => s.title_by === "fallback");
  return best ? best.title : firstLineTitle(firstText);
}

export type RenameCheck = { ok: true; title: string | null } | { ok: false };

/** 改名输入：去控制字符与首尾空白；清空 = 撤销改名（title 为 null）；超过 80 个字符不接受。 */
export function checkRename(raw: string): RenameCheck {
  // eslint-disable-next-line no-control-regex
  const clean = raw.replace(/[\u0000-\u001f\u007f]/g, " ").replace(/\s+/g, " ").trim();
  if (clean.length === 0) return { ok: true, title: null };
  if ([...clean].length > RENAME_MAX) return { ok: false };
  return { ok: true, title: clean };
}

// ── 共享表：改名 / 重新生成后的结果。null 表示「已撤销，走自动或首行」。
const overrides = new Map<string, StoredTitle | null>();
const listeners = new Set<() => void>();
let version = 0;

export function setTitleOverride(threadId: string, value: StoredTitle | null): void {
  overrides.set(threadId, value);
  version++;
  listeners.forEach((l) => l());
}

export function getTitleOverride(threadId: string): StoredTitle | null | undefined {
  return overrides.get(threadId);
}

/** 测试用。 */
export function __resetTitleOverrides(): void {
  overrides.clear();
  version++;
  listeners.forEach((l) => l());
}

/** 订阅共享表，让读标题的组件在改名后重画。 */
export function useTitleOverrideVersion(): number {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
    () => version,
    () => version,
  );
}

function base(): string {
  return resolveBrowserApiBase() || "/api";
}

async function post(path: string, body?: unknown): Promise<Record<string, unknown>> {
  const r = await fetch(`${base()}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!r.ok) throw new Error(`${r.status}`);
  const json: unknown = await r.json().catch(() => ({}));
  return json && typeof json === "object" ? (json as Record<string, unknown>) : {};
}

/** 改名；`title` 为空串表示撤销。成功后写共享表并返回新的已存标题（撤销为 null）。 */
export async function renameThread(threadId: string, title: string): Promise<StoredTitle | null> {
  await post(`/threads/${encodeURIComponent(threadId)}/title`, { title });
  const next: StoredTitle | null = title ? { title, title_by: "user" } : null;
  setTitleOverride(threadId, next);
  return next;
}

/** 重新生成标题；后端返回 `{title, title_by:"model"}`。 */
export async function regenerateThreadTitle(threadId: string): Promise<StoredTitle | null> {
  const body = await post(`/threads/${encodeURIComponent(threadId)}/title/regenerate`);
  const next = readStoredTitle(body);
  if (next) setTitleOverride(threadId, next);
  return next;
}
