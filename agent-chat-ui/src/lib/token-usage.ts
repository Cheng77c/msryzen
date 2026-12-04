/**
 * 从线程消息与状态里汇总 token 用量：当前上下文规模、压缩阈值、缓存命中、累计。
 * 每条 AI 消息的 `usage_metadata.input_tokens` 是那次模型调用的完整提示词，
 * 所以最近一次的 input 就是当前上下文规模。缺字段一律按没有处理，不抛错。
 */

// Matches backend CompactionSettings defaults (1M window, trigger_ratio=0.8, target_ratio=0.20875).
// Backend default trigger_cap_tokens is 200_000 (D-776), which caps the trigger for large windows.
// Backend context.compaction_limits takes precedence when present; parity is guarded by tests/agent/test_compaction.py.
export const DEFAULT_TRIGGER_TOKENS = 200_000;
export const DEFAULT_TARGET_TOKENS = 41_750;
const DEFAULT_WINDOW_TOKENS = 1_000_000;
const DEFAULT_TRIGGER_RATIO = 0.8;
export const DEFAULT_TRIGGER_CAP_TOKENS = 200_000;
const DEFAULT_TARGET_RATIO = 0.20875;
const RECENT_CALLS = 20;

export type ActiveModelHint = {
  modelId?: string | null;
  contextWindow?: number | null;
};

export type TokenUsageSummary = {
  latest: { input: number; cached: number; output: number } | null;
  contextTokens: number;
  contextWindow: number | null;
  triggerTokens: number;
  targetTokens: number;
  fillRatio: number;
  cacheHitLatest: number | null;
  cacheHitRecent: number | null;
  cacheSupported: boolean | null;
  totals: { input: number; cached: number; output: number; calls: number };
  summarizedMessages: number;
  compacted: boolean;
};

type Call = { input: number; cached: number; output: number; cacheSupported: boolean };

/** 后端摘要里的 token 聚合（`/thread-digest` 的 `token`）：覆盖范围之内的全部调用。 */
export type TokenBase = {
  latest: { input: number; cached: number; output: number } | null;
  recent: { input: number; cached: number; output: number }[];
  totals: { input: number; cached: number; output: number };
  calls: number;
  cache_supported?: boolean | null;
};

function num(v: unknown): number {
  return typeof v === "number" && Number.isFinite(v) && v > 0 ? v : 0;
}

function positive(v: unknown, fallback: number): number {
  return typeof v === "number" && Number.isFinite(v) && v > 0 ? v : fallback;
}

function rec(v: unknown): Record<string, unknown> | null {
  return v && typeof v === "object" && !Array.isArray(v)
    ? (v as Record<string, unknown>)
    : null;
}

const hasOwn = (obj: Record<string, unknown> | null, key: string): boolean =>
  obj !== null && Object.prototype.hasOwnProperty.call(obj, key);

const hasNonNull = (
  obj: Record<string, unknown> | null,
  keys: readonly string[],
): boolean =>
  obj !== null && keys.some((k) => obj[k] !== null && obj[k] !== undefined);

const firstFinite = (
  candidates: readonly [Record<string, unknown> | null, string][],
): number => {
  for (const [obj, key] of candidates) {
    if (obj === null || !Object.prototype.hasOwnProperty.call(obj, key)) {
      continue;
    }
    const value = obj[key];
    if (typeof value === "number" && Number.isFinite(value)) return value;
  }
  return 0;
};

const hasCacheSignal = (
  details: Record<string, unknown> | null,
  tokenUsage: Record<string, unknown> | null,
  promptDetails: Record<string, unknown> | null,
  rawUsage: Record<string, unknown> | null,
): boolean => {
  if (hasOwn(details, "cache_read") || hasOwn(details, "cache_creation")) {
    return true;
  }
  if (hasNonNull(promptDetails, ["cached_tokens"])) return true;
  if (
    hasNonNull(tokenUsage, [
      "prompt_cache_hit_tokens",
      "prompt_cache_miss_tokens",
    ])
  ) {
    return true;
  }
  return hasNonNull(rawUsage, [
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
  ]);
};

const isRawAnthropicUsage = (
  u: Record<string, unknown> | null,
  tokenUsage: Record<string, unknown> | null,
  rawUsage: Record<string, unknown> | null,
): boolean =>
  u === null &&
  tokenUsage === null &&
  hasNonNull(rawUsage, [
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
  ]);

const effectiveInputTokens = (
  inputTokens: number,
  cacheRead: number,
  cacheWrite: number,
  cacheExclusive = false,
): number => {
  const tokens = Math.max(0, inputTokens);
  const cache = Math.max(0, cacheRead) + Math.max(0, cacheWrite);
  if (cacheExclusive) return tokens + cache;
  return tokens >= cache ? tokens : tokens + cache;
};

const resolveCacheSupported = (
  baseSupported: boolean | null,
  fresh: readonly Call[],
): boolean | null => {
  const freshSupported = fresh.length
    ? fresh.some((c) => c.cacheSupported)
    : null;
  if (baseSupported === true || freshSupported === true) {
    return true;
  }
  if (baseSupported === false || freshSupported === false) {
    return false;
  }
  return null;
};

function callOf(message: unknown): Call | null {
  const m = rec(message);
  if (!m || m.type !== "ai") return null;
  const u = rec(m.usage_metadata);
  const resp = rec(m.response_metadata);
  const tokenUsage = rec(resp?.token_usage);
  const rawUsage = rec(resp?.usage);
  if (!u && !tokenUsage && !rawUsage) return null;

  const details = rec(u?.input_token_details);
  const promptDetails = rec(tokenUsage?.prompt_tokens_details);
  const rawInput = firstFinite([
    [u, "input_tokens"],
    [tokenUsage, "prompt_tokens"],
    [rawUsage, "input_tokens"],
  ]);
  const output = Math.max(
    0,
    firstFinite([
      [u, "output_tokens"],
      [tokenUsage, "completion_tokens"],
      [rawUsage, "output_tokens"],
    ]),
  );
  const cacheRead = Math.max(
    0,
    firstFinite([
      [details, "cache_read"],
      [promptDetails, "cached_tokens"],
      [tokenUsage, "prompt_cache_hit_tokens"],
      [rawUsage, "cache_read_input_tokens"],
    ]),
  );
  const cacheWrite = Math.max(
    0,
    firstFinite([
      [details, "cache_creation"],
      [rawUsage, "cache_creation_input_tokens"],
    ]),
  );
  const input = effectiveInputTokens(
    rawInput,
    cacheRead,
    cacheWrite,
    isRawAnthropicUsage(u, tokenUsage, rawUsage),
  );
  if (!input && !output) return null;
  const cached = Math.min(cacheRead, input);
  const cacheSupported = hasCacheSignal(
    details,
    tokenUsage,
    promptDetails,
    rawUsage,
  );
  return { input, cached, output, cacheSupported };
}

function ratio(calls: { input: number; cached: number }[]): number | null {
  const input = calls.reduce((s, c) => s + c.input, 0);
  if (!input) return null;
  return calls.reduce((s, c) => s + c.cached, 0) / input;
}

/** Mirrors backend compute_compaction_budgets single formula for a declared window. */
export function windowCompactionDefaults(contextWindow: number): {
  triggerTokens: number;
  targetTokens: number;
} {
  const window = contextWindow > 0 ? contextWindow : DEFAULT_WINDOW_TOKENS;
  const triggerTokens = Math.max(
    1,
    Math.min(DEFAULT_TRIGGER_CAP_TOKENS, Math.floor(window * DEFAULT_TRIGGER_RATIO)),
  );
  const rawTarget = Math.floor(triggerTokens * DEFAULT_TARGET_RATIO);
  const targetTokens =
    triggerTokens > 1 ? Math.max(1, Math.min(triggerTokens - 1, rawTarget)) : 1;
  return { triggerTokens, targetTokens };
}

/**
 * `base` 在场时，`messages` 只需是摘要没覆盖的那一截：最近一次、最近 20 次与累计
 * 都在摘要基础上叠加，结果与对全量消息直接统计相等。
 */
export function summarizeTokenUsage(
  messages: unknown,
  values: unknown,
  base?: TokenBase | null,
  activeModel?: ActiveModelHint | null,
): TokenUsageSummary {
  const fresh: Call[] = [];
  try {
    if (Array.isArray(messages)) {
      for (const m of messages) {
        const c = callOf(m);
        if (c) fresh.push(c);
      }
    }
  } catch {
    /* 不抛错 */
  }
  const baseRecent = (base?.recent ?? []).map((c) => ({
    ...c,
    cacheSupported: base?.cache_supported ?? true,
  }));
  const calls = base ? [...baseRecent, ...fresh] : fresh;
  const ctx = rec(rec(values)?.context);
  const limits = rec(ctx?.compaction_limits);
  const limitsModelId =
    typeof limits?.model_id === "string" && limits.model_id ? limits.model_id : null;
  const limitsWindow = num(limits?.context_window) || null;
  const activeId =
    typeof activeModel?.modelId === "string" && activeModel.modelId
      ? activeModel.modelId
      : null;
  const activeWindow = num(activeModel?.contextWindow) || null;
  const switchedMidThread = Boolean(
    activeId && limitsModelId && activeId !== limitsModelId,
  );
  const rawTrigger = num(limits?.trigger_tokens);
  const rawTarget = num(limits?.target_tokens);
  const legacyOverflowOnActive = Boolean(
    !limitsModelId && activeWindow && rawTrigger > activeWindow * 0.9,
  );

  let triggerTokens: number;
  let targetTokens: number;
  if (switchedMidThread || !rawTrigger || legacyOverflowOnActive) {
    if (activeWindow) {
      const derived = windowCompactionDefaults(activeWindow);
      triggerTokens = derived.triggerTokens;
      targetTokens = derived.targetTokens;
    } else if (switchedMidThread) {
      triggerTokens = DEFAULT_TRIGGER_TOKENS;
      targetTokens = DEFAULT_TARGET_TOKENS;
    } else {
      triggerTokens = positive(rawTrigger, DEFAULT_TRIGGER_TOKENS);
      targetTokens = positive(rawTarget, DEFAULT_TARGET_TOKENS);
    }
  } else {
    triggerTokens = rawTrigger;
    targetTokens = positive(rawTarget, DEFAULT_TARGET_TOKENS);
  }
  const contextWindow = switchedMidThread
    ? activeWindow
    : (activeWindow ?? limitsWindow);

  const ids = rec(ctx?.running_summary)?.summarized_ids;
  const rawLatest = calls.length ? calls[calls.length - 1] : base?.latest ?? null;
  const latest = rawLatest
    ? { input: rawLatest.input, cached: rawLatest.cached, output: rawLatest.output }
    : null;
  const baseSupported =
    typeof base?.cache_supported === "boolean" ? base.cache_supported : null;
  const cacheSupported = resolveCacheSupported(baseSupported, fresh);
  const contextTokens = latest?.input ?? 0;
  return {
    latest,
    contextTokens,
    contextWindow,
    triggerTokens,
    targetTokens,
    fillRatio: contextTokens / triggerTokens,
    cacheHitLatest: latest && latest.input ? latest.cached / latest.input : null,
    cacheHitRecent: ratio(calls.slice(-RECENT_CALLS)),
    cacheSupported,
    totals: {
      input: (base?.totals.input ?? 0) + fresh.reduce((s, c) => s + c.input, 0),
      cached: (base?.totals.cached ?? 0) + fresh.reduce((s, c) => s + c.cached, 0),
      output: (base?.totals.output ?? 0) + fresh.reduce((s, c) => s + c.output, 0),
      calls: (base?.calls ?? 0) + fresh.length,
    },
    summarizedMessages: Array.isArray(ids) ? ids.length : 0,
    compacted: !!rec(ctx?.compaction) || (Array.isArray(ids) && ids.length > 0),
  };
}

/** 80k / 1.2M 写法；小于一千原样。 */
export function formatTokens(n: number): string {
  if (n < 1000) return String(Math.round(n));
  if (n < 1_000_000) {
    const k = n / 1000;
    return `${k >= 100 ? Math.round(k) : Number(k.toFixed(1))}k`;
  }
  return `${Number((n / 1_000_000).toFixed(1))}M`;
}

export function formatPercent(r: number | null): string {
  return r === null ? "-" : `${Math.round(r * 100)}%`;
}
