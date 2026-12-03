/**
 * 线程聚合摘要（`GET /thread-digest`，设计稿 §4.2-B）与「摘要 ⊕ 直播尾部」的
 * 纯合并函数。每个函数在摘要缺席（null）时与改造前的全量计算逐字相同，
 * 摘要在场时保证：同一份消息，结果与对全量消息做旧计算相等。
 */
import type { Message } from "@langchain/langgraph-sdk";

import type { ArtifactDescriptor } from "@/components/thread/messages/artifacts/ArtifactCard";
import { collectArtifacts } from "@/components/thread/messages/artifacts/lib/collect-artifacts";
import { getContentString } from "@/components/thread/utils";
import { hasPlatformContext } from "@/lib/message-visibility";
import { firstLineTitle, getTitleOverride, type StoredTitle, type TitleBy } from "@/lib/session-title";

export type DigestCall = { input: number; cached: number; output: number };

export interface DigestJobSubmission {
  node_id: string;
  job_group_id?: string | null;
  root_id?: string | null;
  tool?: string | null;
  status?: string | null;
  output_dir?: string | null;
  submitted_at?: string | null;
}

export interface ThreadDigest {
  tip?: string | null;
  /** 摘要覆盖的消息总数。 */
  total: number;
  /** 摘要覆盖到的最后一条消息的 id；没有（空线程或老消息无 id）为 null。 */
  last_message_id?: string | null;
  title: string;
  /** Source of the stored title; absent for an unstored first-line cut. */
  title_by?: TitleBy | null;
  job_submissions: DigestJobSubmission[];
  artifacts: ArtifactDescriptor[];
  analyzed_nodes: string[];
  token: {
    latest: DigestCall | null;
    recent: DigestCall[];
    totals: { input: number; cached: number; output: number };
    calls: number;
    cache_supported?: boolean | null;
  };
  registrations: number;
  has_terminal: boolean;
  has_plan_result: boolean;
}

const num = (v: unknown): number => (typeof v === "number" && Number.isFinite(v) ? v : 0);
const call = (v: unknown): DigestCall | null =>
  v && typeof v === "object"
    ? {
        input: num((v as DigestCall).input),
        cached: num((v as DigestCall).cached),
        output: num((v as DigestCall).output),
      }
    : null;

/** 接口返回的 JSON → ThreadDigest；缺字段补零值，不是对象返回 null。 */
export function normalizeDigest(raw: unknown): ThreadDigest | null {
  if (!raw || typeof raw !== "object") return null;
  const r = raw as Record<string, unknown>;
  const tok = (r.token && typeof r.token === "object" ? r.token : {}) as Record<string, unknown>;
  const totals = (tok.totals && typeof tok.totals === "object" ? tok.totals : {}) as Record<string, unknown>;
  return {
    tip: typeof r.tip === "string" ? r.tip : null,
    total: num(r.total),
    last_message_id: typeof r.last_message_id === "string" ? r.last_message_id : null,
    title: typeof r.title === "string" ? r.title : "",
    title_by: r.title_by === "user" || r.title_by === "model" || r.title_by === "fallback" ? r.title_by : null,
    job_submissions: Array.isArray(r.job_submissions) ? (r.job_submissions as DigestJobSubmission[]) : [],
    artifacts: Array.isArray(r.artifacts) ? (r.artifacts as ArtifactDescriptor[]) : [],
    analyzed_nodes: Array.isArray(r.analyzed_nodes)
      ? r.analyzed_nodes.filter((id): id is string => typeof id === "string" && id.length > 0)
      : [],
    token: {
      latest: call(tok.latest),
      recent: Array.isArray(tok.recent)
        ? (tok.recent.map(call).filter(Boolean) as DigestCall[])
        : [],
      totals: { input: num(totals.input), cached: num(totals.cached), output: num(totals.output) },
      calls: num(tok.calls),
      cache_supported: typeof tok.cache_supported === "boolean" ? tok.cache_supported : null,
    },
    registrations: num(r.registrations),
    has_terminal: r.has_terminal === true,
    has_plan_result: r.has_plan_result === true,
  };
}

/**
 * 直播消息里摘要**没覆盖**的那一截（计数类聚合与自动聚焦只能数这一截，否则会
 * 重复计入）。优先按 `last_message_id` 定位；摘要没给时按条数：直播条数超过
 * `total` 才有新增。直播里找不到锚点时按「都已覆盖」处理（摘要比直播新）。
 */
export function liveSinceDigest(
  digest: ThreadDigest | null,
  live: readonly Message[],
): Message[] {
  if (!digest) return live as Message[];
  const anchor = digest.last_message_id;
  if (anchor) {
    for (let i = live.length - 1; i >= 0; i--) {
      if (live[i]?.id === anchor) return live.slice(i + 1);
    }
    return [];
  }
  if (digest.total === 0) return live as Message[];
  return live.length > digest.total ? live.slice(digest.total) : [];
}

/** 产物清单：同 id 取最大 version（幂等），顺序为首次出现顺序。 */
export function artifactsWithDigest(
  digest: ThreadDigest | null,
  live: Message[],
): ArtifactDescriptor[] {
  if (!digest) return collectArtifacts(live);
  const byId = new Map<string, ArtifactDescriptor>();
  for (const a of [...digest.artifacts, ...collectArtifacts(live)]) {
    const seen = byId.get(a.artifact_id);
    if (!seen || a.version >= seen.version) byId.set(a.artifact_id, a);
  }
  return Array.from(byId.values());
}

function hasToolResult(messages: readonly Message[], name: string): boolean {
  return messages.some(
    (m) => m.type === "tool" && (m as { name?: string }).name === name,
  );
}

export const hasTerminalWithDigest = (digest: ThreadDigest | null, live: Message[]) =>
  (digest?.has_terminal ?? false) || hasToolResult(live, "terminal");

export const hasPlanResultWithDigest = (digest: ThreadDigest | null, live: Message[]) =>
  (digest?.has_plan_result ?? false) || hasToolResult(live, "update_plan");

/** `register_toolpack` 结果条数：摘要计数 + 直播里摘要未覆盖的那几条。 */
export function registrationsWithDigest(
  digest: ThreadDigest | null,
  live: readonly Message[],
  count: (messages: readonly Message[]) => number,
): number {
  return digest
    ? digest.registrations + count(liveSinceDigest(digest, live))
    : count(live);
}

function readKwargs(m: Message): Record<string, unknown> | undefined {
  const ak = (m as { additional_kwargs?: unknown }).additional_kwargs;
  return ak && typeof ak === "object" && !Array.isArray(ak)
    ? (ak as Record<string, unknown>)
    : undefined;
}

function isTitleExcludedHuman(m: Message): boolean {
  if (m.type !== "human") return true;
  if (typeof m.id === "string" && m.id.startsWith("do-not-render-")) return true;
  if (hasPlatformContext(m)) return true;
  const ak = readKwargs(m);
  if (!ak) return false;
  if (ak.skill_invocation) return true;
  return Boolean(
    ak.system_event &&
      typeof ak.system_event === "object" &&
      !Array.isArray(ak.system_event),
  );
}

function readPlatformAction(m: Message): Record<string, unknown> | undefined {
  if (m.type !== "human") return undefined;
  const ak = readKwargs(m);
  const raw = ak?.platform_action;
  return raw && typeof raw === "object" && !Array.isArray(raw)
    ? (raw as Record<string, unknown>)
    : undefined;
}

/** Extract deduplicated node IDs from analyze_node platform_action messages in order. */
export function extractAnalyzedNodes(messages: readonly Message[]): string[] {
  const seen = new Set<string>();
  for (const m of messages) {
    const action = readPlatformAction(m);
    if (action?.kind === "analyze_node" && typeof action.node_id === "string" && action.node_id) {
      seen.add(action.node_id);
    }
  }
  return Array.from(seen);
}

/** Merge persisted digest analyzed_nodes with live messages into an analyzed node ID set. */
export function analyzedNodesWithDigest(
  digest: ThreadDigest | null,
  live: readonly Message[],
): Set<string> {
  const merged = new Set<string>(digest?.analyzed_nodes ?? []);
  for (const id of extractAnalyzedNodes(live)) {
    merged.add(id);
  }
  return merged;
}

/** 会话标题的退回值：第一条 human 的首行，≤60 字。尾部窗口里取不到第一条，所以摘要为准。 */
export function titleFromMessages(messages: readonly Message[]): string {
  const firstHuman = messages.find((m) => !isTitleExcludedHuman(m));
  if (!firstHuman) return "";
  const ak = readKwargs(firstHuman);
  const raw =
    typeof ak?.display_text === "string"
      ? ak.display_text
      : getContentString(firstHuman.content);
  return raw.trim().split("\n")[0].slice(0, 60);
}

/**
 * 会话标题（与侧栏同源）：user > model > 首行前 60 字。`threadId` 给出时，改名 / 重新生成的结果
 * （共享表）优先于摘要里的标题。
 */
export function titleWithDigest(
  digest: ThreadDigest | null,
  live: readonly Message[],
  threadId?: string | null,
): string {
  const override = threadId ? getTitleOverride(threadId) : undefined;
  const fromDigest: StoredTitle | null =
    digest && digest.title && digest.title_by ? { title: digest.title, title_by: digest.title_by } : null;
  const stored = override === undefined ? fromDigest : override;
  const fallback =
    digest && digest.total > 0 ? firstLineTitle(digest.title) : titleFromMessages(live);
  return stored ? stored.title : fallback;
}
