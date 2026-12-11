/**
 * 对拍：同一份消息分别交给前端纯函数和后端 `GET /thread-digest` 的 Python 实现，
 * 结果必须一致（设计稿 long-thread-loading.md §4.2-B / §4.4 P2）。
 *
 * 前端这边算出来的结果是 `__fixtures__/thread-digest.expected.json`；后端的
 * `tests/api/test_thread_digest_parity.py` 对同一份消息、同一份期望值断言。两边
 * 都等于它，就彼此相等。改前端规则后用 `UPDATE_PARITY=1 npx vitest run
 * src/lib/thread-digest-parity.test.ts` 重生成，再 diff 看清变了什么，并同步改
 * `topdown_agent/api/thread_digest.py`。
 *
 * 几条规则的原函数不是导出的（`buildJobNodeStatesMap` 在 Stream.tsx，
 * `hasTerminalSession` / `hasPlanResult` 在 dock-registry.ts，两个文件都拖着整棵组件树），
 * 所以这里按函数名从源码里**原样摘出来**转译执行——测的是真代码，不是抄一份。
 * 函数被挪走或改名时这里会明确报错，跟着改摘取位置即可。
 */
import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";
import ts from "typescript";

import { collectArtifacts } from "@/components/thread/messages/artifacts/lib/collect-artifacts";
import { hasPlatformContext } from "@/lib/message-visibility";
import {
  extractAnalyzedNodes,
  hasPlanResultWithDigest,
  hasTerminalWithDigest,
  titleFromMessages,
} from "@/lib/thread-digest";
import { summarizeTokenUsage } from "@/lib/token-usage";
import { countRegistrations } from "@/lib/tool-registry/useRefreshOnRegistration";

const SRC = path.resolve(__dirname, "..");
const FIXTURES = path.join(__dirname, "__tests__", "__fixtures__");

/** 从 `file` 里摘出名为 `names` 的顶层函数声明，转译后返回可调用对象。 */
function extractFunctions(file: string, names: string[]): Record<string, (...a: any[]) => any> {
  const source = readFileSync(path.join(SRC, file), "utf8");
  const pieces = names.map((name) => {
    const start = source.search(new RegExp(`^(?:export\\s+)?function ${name}\\b`, "m"));
    if (start < 0) throw new Error(`${file}: 找不到顶层函数 ${name}，对拍要跟着改摘取位置`);
    const open = source.indexOf("{", source.indexOf(")", start));
    let depth = 0;
    for (let i = open; i < source.length; i += 1) {
      if (source[i] === "{") depth += 1;
      else if (source[i] === "}" && (depth -= 1) === 0) return source.slice(start, i + 1).replace(/^export\s+/, "");
    }
    throw new Error(`${file}: ${name} 括号不配对`);
  });
  const js = ts.transpileModule(pieces.join("\n"), {
    compilerOptions: { target: ts.ScriptTarget.ES2020 },
  }).outputText;
  return new Function(`${js}\nreturn { ${names.join(", ")} };`)();
}

const stream = extractFunctions("providers/Stream.tsx", [
  "mergeJobNodeState",
  "buildJobNodeStatesMap",
]);

/** Title rules live in lib/thread-digest.ts::titleFromMessages. */
function titleOf(messages: any[]): string {
  const title = titleFromMessages(messages);
  // UTF-16 slice may split a surrogate pair; the backend strips the lone half.
  return title.replace(/[\ud800-\udbff]$/, "");
}

export function frontendDigest(messages: any[]) {
  const usage = summarizeTokenUsage(messages, {});
  return JSON.parse(
    JSON.stringify({
      total: messages.length,
      title: titleOf(messages),
      job_submissions: [...stream.buildJobNodeStatesMap(messages).values()],
      artifacts: collectArtifacts(messages),
      analyzed_nodes: extractAnalyzedNodes(messages),
      token: {
        latest: usage.latest,
        totals: usage.totals,
        cache_hit_recent: usage.cacheHitRecent,
        cache_supported: usage.cacheSupported,
      },
      registrations: countRegistrations(messages),
      // The dock's own checks moved into lib/thread-digest; with no digest they
      // are the plain message scan the dock used before.
      has_terminal: hasTerminalWithDigest(null, messages),
      has_plan_result: hasPlanResultWithDigest(null, messages),
    }),
  );
}

describe("thread digest: frontend pure functions vs the recorded answer", () => {
  const messages = JSON.parse(
    readFileSync(path.join(FIXTURES, "thread-digest.messages.json"), "utf8"),
  ).messages;
  const expectedPath = path.join(FIXTURES, "thread-digest.expected.json");

  it("matches thread-digest.expected.json (the backend asserts the same file)", () => {
    const actual = frontendDigest(messages);
    if (process.env.UPDATE_PARITY) writeFileSync(expectedPath, JSON.stringify(actual, null, 1) + "\n");
    expect(actual).toEqual(JSON.parse(readFileSync(expectedPath, "utf8")));
  });

  it("the fixture really exercises the rules (a vacuous fixture proves nothing)", () => {
    const d = frontendDigest(messages);
    expect(d.job_submissions.length).toBeGreaterThanOrEqual(3);
    expect(d.artifacts.map((a: any) => a.artifact_id)).toEqual(["a1", "a2", "a3"]);
    expect(d.analyzed_nodes.length).toBeGreaterThanOrEqual(2);
    expect(d.token.totals.calls).toBeGreaterThan(20);
    expect(d.registrations).toBe(2);
    expect(d.has_terminal && d.has_plan_result).toBe(true);
    expect(
      messages.some((m: Record<string, unknown>) => hasPlatformContext(m)),
    ).toBe(true);
  });

  it("matches backend on malformed system_event: [] (non-dict stays visible in title)", () => {
    const malformed = [
      {
        id: "sys-arr-0",
        type: "human",
        content: "Visible when system_event is an array",
        additional_kwargs: { system_event: [] },
      },
    ];
    expect(frontendDigest(malformed).title).toBe("Visible when system_event is an array");
  });

  it("matches backend on platform_context objects (excluded) vs malformed values (visible)", () => {
    for (const payload of [{ v: 1, items: ["goal"] }, {}]) {
      const hidden = [
        {
          id: "ctx-0",
          type: "human",
          content: "[平台上下文，非用户输入]\nTurn context",
          additional_kwargs: { platform_context: payload },
        },
        {
          id: "h-1",
          type: "human",
          content: "Visible title",
          additional_kwargs: {},
        },
      ];
      const digest = frontendDigest(hidden);
      expect(digest.total).toBe(2);
      expect(digest.title).toBe("Visible title");
    }

    for (const malformed of [[], "raw", null]) {
      const visible = [
        {
          id: "ctx-bad",
          type: "human",
          content: "Visible when platform_context is malformed",
          additional_kwargs: { platform_context: malformed },
        },
      ];
      expect(frontendDigest(visible).title).toBe("Visible when platform_context is malformed");
    }
  });

  it("matches backend on multi-provider response_metadata cache extraction and external cache denominator", () => {
    const providerMessages = [
      {
        id: "m-ext",
        type: "ai",
        usage_metadata: {
          input_tokens: 500,
          output_tokens: 20,
          input_token_details: { cache_read: 4000, cache_creation: 1000 },
        },
      },
      {
        id: "m-ds",
        type: "ai",
        response_metadata: {
          token_usage: {
            prompt_tokens: 1000,
            completion_tokens: 10,
            prompt_cache_hit_tokens: 700,
          },
        },
      },
      {
        id: "m-oa",
        type: "ai",
        response_metadata: {
          token_usage: {
            prompt_tokens: 1000,
            completion_tokens: 10,
            prompt_tokens_details: { cached_tokens: 500 },
          },
        },
      },
      {
        id: "m-anth",
        type: "ai",
        response_metadata: {
          usage: {
            input_tokens: 200,
            output_tokens: 15,
            cache_read_input_tokens: 800,
            cache_creation_input_tokens: 100,
          },
        },
      },
    ];
    const digest = frontendDigest(providerMessages);
    expect(digest.token.cache_supported).toBe(true);
    expect(digest.token.latest).toEqual({ input: 1100, cached: 800, output: 15 });
    expect(digest.token.totals).toEqual({ input: 8600, cached: 6000, output: 55, calls: 4 });
    expect(digest.token.cache_hit_recent).toBeCloseTo(6000 / 8600);
  });

  it("matches backend on non-cache prompt_tokens_details and raw Anthropic input_tokens >= cache", () => {
    for (const details of [{}, { audio_tokens: 0 }, { cached_tokens: null }]) {
      const digest = frontendDigest([
        {
          id: "oa-nocache",
          type: "ai",
          response_metadata: {
            token_usage: {
              prompt_tokens: 500,
              completion_tokens: 10,
              prompt_tokens_details: details,
            },
          },
        },
      ]);
      expect(digest.token.cache_supported).toBe(false);
      expect(digest.token.latest).toEqual({ input: 500, cached: 0, output: 10 });
    }

    const rawAnthropic = frontendDigest([
      {
        id: "anth-large-uncached",
        type: "ai",
        response_metadata: {
          usage: {
            input_tokens: 5000,
            output_tokens: 25,
            cache_read_input_tokens: 3000,
            cache_creation_input_tokens: 1000,
          },
        },
      },
    ]);
    expect(rawAnthropic.token.cache_supported).toBe(true);
    expect(rawAnthropic.token.latest).toEqual({ input: 9000, cached: 3000, output: 25 });
    expect(rawAnthropic.token.totals).toEqual({ input: 9000, cached: 3000, output: 25, calls: 1 });
  });
});
