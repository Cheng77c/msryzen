import { describe, expect, it } from "vitest";

import {
  formatTokens,
  summarizeTokenUsage,
  windowCompactionDefaults,
} from "./token-usage";

const ai = (input: number, cached = 0, output = 10) => ({
  type: "ai",
  usage_metadata: {
    input_tokens: input,
    output_tokens: output,
    total_tokens: input + output,
    input_token_details: { cache_read: cached },
  },
});

describe("summarizeTokenUsage", () => {
  it("没有用量：latest 为空，用默认阈值，不抛错", () => {
    const s = summarizeTokenUsage([{ type: "human" }, { type: "ai" }, null, 3], undefined);
    expect(s.latest).toBeNull();
    expect(s.totals.calls).toBe(0);
    expect(s.triggerTokens).toBe(200000);
    expect(s.targetTokens).toBe(41750);
    expect(s.cacheHitRecent).toBeNull();
    expect(summarizeTokenUsage(undefined, null).latest).toBeNull();
  });

  it("最近一次 input 是当前上下文；缺 usage 的消息被跳过", () => {
    const s = summarizeTokenUsage([ai(1000, 500), { type: "ai" }, ai(80000, 20000, 153)], {});
    expect(s.contextTokens).toBe(80000);
    expect(s.latest).toEqual({ input: 80000, cached: 20000, output: 153 });
    expect(s.fillRatio).toBeCloseTo(80000 / 200000);
    expect(s.cacheHitLatest).toBeCloseTo(0.25);
    expect(s.totals).toEqual({ input: 81000, cached: 20500, output: 163, calls: 2 });
  });

  it("近期缓存命中按 token 加权，只看最后 20 次", () => {
    const s = summarizeTokenUsage([ai(100, 100), ai(900, 0)], {});
    expect(s.cacheHitRecent).toBeCloseTo(0.1); // 加权，不是 (1+0)/2
    const many = [ai(1000, 1000), ...Array.from({ length: 20 }, () => ai(1000, 0))];
    expect(summarizeTokenUsage(many, {}).cacheHitRecent).toBe(0);
  });

  it("读取压缩阈值、摘要覆盖条数与压缩标记", () => {
    const s = summarizeTokenUsage([ai(10)], {
      context: {
        compaction_limits: { trigger_tokens: 200000, target_tokens: 80000 },
        running_summary: { summary: "x", summarized_ids: ["a", "b", "c"] },
        compaction: { masked_until: 3, l2_at: 5 },
      },
    });
    expect(s.triggerTokens).toBe(200000);
    expect(s.targetTokens).toBe(80000);
    expect(s.summarizedMessages).toBe(3);
    expect(s.compacted).toBe(true);
    expect(summarizeTokenUsage([ai(10)], { context: {} }).compacted).toBe(false);
  });

  it("formatTokens：80k / 1.2M", () => {
    expect(formatTokens(950)).toBe("950");
    expect(formatTokens(80000)).toBe("80k");
    expect(formatTokens(79330)).toBe("79.3k");
    expect(formatTokens(1_200_000)).toBe("1.2M");
  });

  it("模型窗口与中途切换模型时：压缩阈值立即跟随新模型窗口", () => {
    const state256k = {
      context: {
        compaction_limits: {
          trigger_tokens: 150400,
          target_tokens: 84160,
          model_id: "p1::claude-256k",
          context_window: 256000,
        },
      },
    };
    // 同模型：保留后端已校准的 trigger/target
    const same = summarizeTokenUsage([ai(30000, 15000)], state256k, null, {
      modelId: "p1::claude-256k",
      contextWindow: 256000,
    });
    expect(same.triggerTokens).toBe(150400);
    expect(same.targetTokens).toBe(84160);
    expect(same.contextWindow).toBe(256000);

    // 切到 32k 小窗口模型：在下一轮发生前立即按 32k 窗口重算阈值并提示过线
    const switchedSmall = summarizeTokenUsage([ai(30000, 15000)], state256k, null, {
      modelId: "p2::qwen-32k",
      contextWindow: 32000,
    });
    const expected32k = windowCompactionDefaults(32000);
    expect(expected32k).toEqual({ triggerTokens: 25600, targetTokens: 5344 });
    expect(switchedSmall.triggerTokens).toBe(expected32k.triggerTokens);
    expect(switchedSmall.targetTokens).toBe(expected32k.targetTokens);
    expect(switchedSmall.contextWindow).toBe(32000);
    expect(switchedSmall.fillRatio).toBeGreaterThan(1);

    // 切到 1M 大窗口模型
    const switchedLarge = summarizeTokenUsage([ai(30000, 15000)], state256k, null, {
      modelId: "p3::gemini-1m",
      contextWindow: 1_000_000,
    });
    expect(switchedLarge.triggerTokens).toBe(200000);
    expect(switchedLarge.targetTokens).toBe(41750);
    expect(switchedLarge.contextWindow).toBe(1_000_000);
  });

  it("supports cache when any call reports cache fields, false when all lack cache, null when no calls", () => {
    expect(summarizeTokenUsage([], {}).cacheSupported).toBeNull();
    expect(summarizeTokenUsage([ai(1000, 0)], {}).cacheSupported).toBe(true);
    const noCache = { type: "ai", usage_metadata: { input_tokens: 1000, output_tokens: 20 } };
    expect(summarizeTokenUsage([noCache], {}).cacheSupported).toBe(false);
    expect(summarizeTokenUsage([noCache, noCache], {}).cacheSupported).toBe(false);
    expect(summarizeTokenUsage([ai(1000, 500), noCache], {}).cacheSupported).toBe(true);
    const withBase = summarizeTokenUsage(
      [ai(500, 100)],
      {},
      { latest: { input: 100, cached: 0, output: 10 }, recent: [], totals: { input: 100, cached: 0, output: 10 }, calls: 1, cache_supported: false },
    );
    expect(withBase.cacheSupported).toBe(true);
    const allUnsupportedWithBase = summarizeTokenUsage(
      [noCache],
      {},
      { latest: { input: 100, cached: 0, output: 10 }, recent: [], totals: { input: 100, cached: 0, output: 10 }, calls: 1, cache_supported: false },
    );
    expect(allUnsupportedWithBase.cacheSupported).toBe(false);
  });

  it("handles turn-1 cache_creation only or missing details followed by turn-2 cache hit", () => {
    const turn1Creation = {
      type: "ai",
      usage_metadata: {
        input_tokens: 19581,
        output_tokens: 1,
        input_token_details: { cache_creation: 2897 },
      },
    };
    const turn2Hit = {
      type: "ai",
      usage_metadata: {
        input_tokens: 19581,
        output_tokens: 1,
        input_token_details: { cache_creation: 0, cache_read: 19564 },
      },
    };
    const s1 = summarizeTokenUsage([turn1Creation, turn2Hit], {});
    expect(s1.cacheSupported).toBe(true);
    expect(s1.cacheHitLatest).toBeCloseTo(19564 / 19581);
    expect(s1.cacheHitRecent).toBeCloseTo(19564 / (19581 * 2));

    const turn1NoDetails = {
      type: "ai",
      usage_metadata: { input_tokens: 1000, output_tokens: 10 },
    };
    const s2 = summarizeTokenUsage([turn1NoDetails, ai(1000, 800, 10)], {});
    expect(s2.cacheSupported).toBe(true);
    expect(s2.cacheHitLatest).toBeCloseTo(0.8);
    expect(s2.cacheHitRecent).toBeCloseTo(0.4);
  });

  it("extracts cache usage from provider response_metadata fallbacks", () => {
    const deepseek = {
      type: "ai",
      response_metadata: {
        token_usage: {
          prompt_tokens: 1000,
          completion_tokens: 10,
          prompt_cache_hit_tokens: 700,
        },
      },
    };
    const openai = {
      type: "ai",
      response_metadata: {
        token_usage: {
          prompt_tokens: 1000,
          completion_tokens: 10,
          prompt_tokens_details: { cached_tokens: 500 },
        },
      },
    };
    const anthropic = {
      type: "ai",
      response_metadata: {
        usage: {
          input_tokens: 200,
          output_tokens: 15,
          cache_read_input_tokens: 800,
          cache_creation_input_tokens: 100,
        },
      },
    };
    const s = summarizeTokenUsage([deepseek, openai, anthropic], {});
    expect(s.cacheSupported).toBe(true);
    expect(s.latest).toEqual({ input: 1100, cached: 800, output: 15 });
    expect(s.totals).toEqual({ input: 3100, cached: 2000, output: 35, calls: 3 });
  });

  it("normalizes external cache counts into total input tokens", () => {
    const external = {
      type: "ai",
      usage_metadata: {
        input_tokens: 500,
        output_tokens: 20,
        input_token_details: { cache_read: 4000, cache_creation: 1000 },
      },
    };
    const s = summarizeTokenUsage([external], {});
    expect(s.cacheSupported).toBe(true);
    expect(s.latest).toEqual({ input: 5500, cached: 4000, output: 20 });
    expect(s.contextTokens).toBe(5500);
    expect(s.cacheHitLatest).toBeCloseTo(4000 / 5500);
    expect(s.cacheHitRecent).toBeCloseTo(4000 / 5500);
  });

  it("treats empty, audio-only, or null cached_tokens prompt_tokens_details as cache unsupported", () => {
    for (const details of [{}, { audio_tokens: 0 }, { cached_tokens: null }]) {
      const msg = {
        type: "ai",
        response_metadata: {
          token_usage: {
            prompt_tokens: 500,
            completion_tokens: 10,
            prompt_tokens_details: details,
          },
        },
      };
      const s = summarizeTokenUsage([msg], {});
      expect(s.cacheSupported).toBe(false);
      expect(s.latest).toEqual({ input: 500, cached: 0, output: 10 });
    }
    const zeroCached = {
      type: "ai",
      response_metadata: {
        token_usage: {
          prompt_tokens: 500,
          completion_tokens: 10,
          prompt_tokens_details: { cached_tokens: 0 },
        },
      },
    };
    expect(summarizeTokenUsage([zeroCached], {}).cacheSupported).toBe(true);
  });

  it("adds cache tokens for raw Anthropic response_metadata.usage even when input_tokens >= cache", () => {
    const rawAnthropic = {
      type: "ai",
      response_metadata: {
        usage: {
          input_tokens: 5000,
          output_tokens: 25,
          cache_read_input_tokens: 3000,
          cache_creation_input_tokens: 1000,
        },
      },
    };
    const s = summarizeTokenUsage([rawAnthropic], {});
    expect(s.cacheSupported).toBe(true);
    expect(s.latest).toEqual({ input: 9000, cached: 3000, output: 25 });
    expect(s.cacheHitLatest).toBeCloseTo(3000 / 9000);
  });

  it("preserves base + fresh === full recomputation associativity when switching models mid-thread", () => {
    const state = {
      context: {
        compaction_limits: {
          trigger_tokens: 150000,
          target_tokens: 80000,
          model_id: "p1::claude",
          context_window: 200000,
        },
      },
    };
    const activeModel = {
      modelId: "p2::local-nocache",
      contextWindow: 64000,
    };
    const cachedMsg = ai(1000, 800, 20);
    const noCacheMsg = {
      type: "ai",
      usage_metadata: { input_tokens: 1200, output_tokens: 10 },
    };

    const pairs: [unknown, unknown, boolean][] = [
      [cachedMsg, noCacheMsg, true],
      [noCacheMsg, cachedMsg, true],
      [noCacheMsg, noCacheMsg, false],
    ];
    for (const [m1, m2, expectedSupported] of pairs) {
      const first = summarizeTokenUsage([m1], state, null, activeModel);
      const baseFromFirst = {
        latest: first.latest,
        recent: first.latest ? [first.latest] : [],
        totals: {
          input: first.totals.input,
          cached: first.totals.cached,
          output: first.totals.output,
        },
        calls: first.totals.calls,
        cache_supported: first.cacheSupported,
      };
      const incremental = summarizeTokenUsage([m2], state, baseFromFirst, activeModel);
      const full = summarizeTokenUsage([m1, m2], state, null, activeModel);
      expect(incremental.cacheSupported).toBe(expectedSupported);
      expect(incremental).toEqual(full);
    }
  });
});
