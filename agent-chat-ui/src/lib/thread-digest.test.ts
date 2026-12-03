/**
 * 对拍：同一份消息，「摘要 ⊕ 直播尾部」的结果必须等于对全量消息做旧计算
 * （设计稿 §4.4 P2 验收）。摘要由测试里的参考实现按 `/thread-digest` 契约从
 * 前缀消息生成，直播尾部取三种形态（只有新增 / 与摘要重叠 / 全量）。
 */
import type { Message } from "@langchain/langgraph-sdk";
import { describe, expect, it } from "vitest";

import { collectArtifacts } from "@/components/thread/messages/artifacts/lib/collect-artifacts";
import { countRegistrations } from "@/lib/tool-registry/useRefreshOnRegistration";
import { buildJobNodeStatesMap, digestJobNodeStates } from "@/providers/Stream";

import { __resetTitleOverrides, setTitleOverride } from "./session-title";
import { summarizeTokenUsage } from "./token-usage";
import {
  analyzedNodesWithDigest,
  artifactsWithDigest,
  extractAnalyzedNodes,
  hasPlanResultWithDigest,
  hasTerminalWithDigest,
  liveSinceDigest,
  normalizeDigest,
  registrationsWithDigest,
  titleFromMessages,
  titleWithDigest,
  type ThreadDigest,
} from "./thread-digest";

const tool = (id: string, name: string, body: unknown): Message =>
  ({ id, type: "tool", name, tool_call_id: id, content: JSON.stringify(body) }) as Message;
const ai = (id: string, input: number, cached: number, output: number): Message =>
  ({
    id,
    type: "ai",
    content: "x",
    usage_metadata: {
      input_tokens: input,
      output_tokens: output,
      total_tokens: input + output,
      input_token_details: { cache_read: cached },
    },
  }) as Message;
const human = (id: string, text: string): Message =>
  ({ id, type: "human", content: text }) as Message;
const artifact = (id: string, aid: string, version: number): Message =>
  tool(id, "write_artifact", {
    data: { artifact_id: aid, version, title: aid, kind: "markdown", mime: "text/markdown", bytes: 1, sha256: "s", url: `/a/${aid}` },
  });
const submission = (id: string, node: string, status: string, group?: string): Message =>
  tool(id, "submit_job", {
    kind: "submission",
    status,
    job_ref: { node_id: node, root_id: "r1", tool: "comet" },
    data: { job_group_id: group ?? null, output_dir: `/o/${node}`, submitted_at: "2026-10-02" },
  });

/** 60 条：长到能切出多个分割点，且覆盖每一类聚合。 */
function fixture(): Message[] {
  const m: Message[] = [human("h0", "第一句\n第二行"), ai("a0", 1000, 0, 50)];
  for (let i = 1; i <= 28; i++) {
    m.push(ai(`a${i}`, 1000 + i * 100, i * 20, 30 + i));
    if (i % 5 === 0) m.push(artifact(`t-art${i}`, `art${i % 3}`, i)); // 同 id 多版本
    if (i % 7 === 0) m.push(submission(`t-sub${i}`, `n${i % 4}`, i % 2 ? "queued" : "running"));
    if (i === 9 || i === 20) m.push(tool(`t-reg${i}`, "register_toolpack", { ok: true }));
    if (i === 12) m.push(tool("t-term", "terminal", { lines: [] }));
    if (i === 18) m.push(tool("t-plan", "update_plan", { ok: true }));
    if (i === 15) m.push(human("h1", "后一句"));
  }
  return m;
}

/** 参考实现：按 `/thread-digest` 契约从一段前缀消息生成摘要。 */
function digestOf(prefix: Message[]): ThreadDigest {
  const calls = prefix
    .filter((x) => x.type === "ai")
    .map((x) => {
      const u = (x as unknown as { usage_metadata: { input_tokens: number; output_tokens: number; input_token_details: { cache_read: number } } }).usage_metadata;
      return { input: u.input_tokens, cached: u.input_token_details.cache_read, output: u.output_tokens };
    });
  const sum = (k: "input" | "cached" | "output") => calls.reduce((s, c) => s + c[k], 0);
  return {
    tip: "tip",
    total: prefix.length,
    last_message_id: prefix.length ? (prefix[prefix.length - 1].id ?? null) : null,
    title: titleFromMessages(prefix),
    job_submissions: [...buildJobNodeStatesMap(prefix).values()].map((s) => ({
      node_id: s.node_id,
      job_group_id: s.job_group_id,
      root_id: s.root_id,
      tool: s.tool,
      status: s.status,
      output_dir: s.output_dir,
      submitted_at: s.submitted_at,
    })),
    artifacts: collectArtifacts(prefix),
    analyzed_nodes: extractAnalyzedNodes(prefix),
    token: {
      latest: calls.length ? calls[calls.length - 1] : null,
      recent: calls.slice(-20),
      totals: { input: sum("input"), cached: sum("cached"), output: sum("output") },
      calls: calls.length,
      cache_supported: calls.length ? true : null,
    },
    registrations: countRegistrations(prefix),
    has_terminal: prefix.some((x) => x.type === "tool" && (x as { name?: string }).name === "terminal"),
    has_plan_result: prefix.some((x) => x.type === "tool" && (x as { name?: string }).name === "update_plan"),
  };
}

const all = fixture();
const SPLITS = [0, 1, 5, 20, 31, 40, all.length - 1, all.length];

/** 每个分割点的三种直播形态：与摘要末尾重叠 1 条 / 重叠 5 条 / 全量（直播永远是线程的后缀，含锚点）。 */
function cases() {
  return SPLITS.flatMap((k) => {
    const d = digestOf(all.slice(0, k));
    return [
      { name: `k=${k} 重叠1条`, d, live: all.slice(Math.max(0, k - 1)) },
      { name: `k=${k} 重叠`, d, live: all.slice(Math.max(0, k - 5)) },
      { name: `k=${k} 全量`, d, live: all },
    ];
  });
}

describe("摘要 ⊕ 直播 与 全量旧计算 对拍", () => {
  it("fixture 覆盖了每类聚合", () => {
    expect(collectArtifacts(all).length).toBe(3);
    expect(buildJobNodeStatesMap(all).size).toBeGreaterThan(1);
    expect(countRegistrations(all)).toBe(2);
  });

  it.each(cases())("产物清单（#2-4）$name", ({ d, live }) => {
    expect(artifactsWithDigest(d, live)).toEqual(collectArtifacts(all));
  });

  it.each(cases())("作业节点状态（#1）$name", ({ d, live }) => {
    const merged = buildJobNodeStatesMap(live, digestJobNodeStates(d));
    expect([...merged.entries()]).toEqual([...buildJobNodeStatesMap(all).entries()]);
  });

  it.each(cases())("终端 / 计划可见（#5-6）$name", ({ d, live }) => {
    expect(hasTerminalWithDigest(d, live)).toBe(true);
    expect(hasPlanResultWithDigest(d, live)).toBe(true);
  });

  it.each(cases())("token 用量（#8）$name", ({ d, live }) => {
    const got = summarizeTokenUsage(liveSinceDigest(d, live), {}, d.token);
    expect(got).toEqual(summarizeTokenUsage(all, {}));
  });

  it.each(cases())("标题（#9）$name", ({ d, live }) => {
    expect(titleWithDigest(d, live)).toBe(titleFromMessages(all));
    expect(titleWithDigest(d, live)).toBe("第一句");
  });

  it.each(cases())("注册条数（#10）$name", ({ d, live }) => {
    expect(registrationsWithDigest(d, live, countRegistrations)).toBe(countRegistrations(all));
  });

  it("没有摘要时全部回退到旧计算", () => {
    expect(artifactsWithDigest(null, all)).toEqual(collectArtifacts(all));
    expect(digestJobNodeStates(null)).toBeUndefined();
    expect(registrationsWithDigest(null, all, countRegistrations)).toBe(2);
    expect(titleWithDigest(null, all)).toBe("第一句");
    expect(liveSinceDigest(null, all)).toBe(all);
    expect(summarizeTokenUsage(all, {}, null)).toEqual(summarizeTokenUsage(all, {}));
  });

  it("只有新增时，只数没覆盖的那一截（#11 的输入）", () => {
    const k = 31;
    const d = digestOf(all.slice(0, k));
    expect(liveSinceDigest(d, all)).toEqual(all.slice(k));
    expect(liveSinceDigest(d, all.slice(k - 5))).toEqual(all.slice(k));
    // 摘要比直播新：找不到锚点按已覆盖处理
    expect(liveSinceDigest(d, all.slice(0, 10))).toEqual([]);
    // 老线程没有 last_message_id：按条数
    const noAnchor = { ...d, last_message_id: null };
    expect(liveSinceDigest(noAnchor, all)).toEqual(all.slice(k));
    expect(liveSinceDigest(noAnchor, all.slice(k - 5))).toEqual([]);
    // 空线程：直播全是新增
    expect(liveSinceDigest(digestOf([]), all)).toEqual(all);
  });

  it("normalizeDigest 补零值、拒绝非对象", () => {
    expect(normalizeDigest(null)).toBeNull();
    const d = normalizeDigest({ total: 3 })!;
    expect(d.token).toEqual({
      latest: null,
      recent: [],
      totals: { input: 0, cached: 0, output: 0 },
      calls: 0,
      cache_supported: null,
    });
    expect(d.artifacts).toEqual([]);
    expect(d.has_terminal).toBe(false);
  });
});

describe("会话标题与侧栏同源（user > model > 首行 60 字）", () => {
  const base = { total: 3, title: "" } as unknown as ThreadDigest;
  const live = [{ id: "h", type: "human", content: "直播首行\n第二行" }] as unknown as Message[];
  it("摘要带 title_by=model：用摘要标题", () => {
    expect(titleWithDigest({ ...base, title: "模型标题", title_by: "model" }, live)).toBe("模型标题");
  });
  it("摘要没有 title_by（旧后端）：首行前 60 字", () => {
    expect(titleWithDigest({ ...base, title: "长".repeat(80) }, live)).toBe("长".repeat(60));
  });
  it("改名结果优先于摘要；撤销后回到摘要", () => {
    setTitleOverride("th", { title: "我的名字", title_by: "user" });
    expect(titleWithDigest({ ...base, title: "模型标题", title_by: "model" }, live, "th")).toBe("我的名字");
    setTitleOverride("th", null);
    expect(titleWithDigest({ ...base, title: "首行", title_by: null }, live, "th")).toBe("首行");
    __resetTitleOverrides();
  });
  it("normalizeDigest 只认 user / model", () => {
    expect(normalizeDigest({ title: "t", title_by: "user" })?.title_by).toBe("user");
    expect(normalizeDigest({ title: "t", title_by: "robot" })?.title_by).toBeNull();
    expect(normalizeDigest({ title: "t" })?.title_by).toBeNull();
  });
});

it("keeps a persisted fallback title in a normalized digest", () => {
  const digest = normalizeDigest({ total: 1, title: "首行标题", title_by: "fallback" });
  expect(digest?.title_by).toBe("fallback");
  expect(titleWithDigest(digest, [])).toBe("首行标题");
});

it("titleFromMessages prefers display_text and skips system_event and skill_invocation", () => {
  const msgs = [
    {
      id: "sys-1",
      type: "human",
      content: "[Automatic notice] wake body",
      additional_kwargs: { system_event: { v: 1, kind: "run_wake" } },
    },
    {
      id: "skill-1",
      type: "human",
      content: "# Skill body",
      additional_kwargs: { skill_invocation: "toppic" },
    },
    {
      id: "h-1",
      type: "human",
      content: "[context: user selected node n1 (toppic, COMPLETED)]\nClean title\nsecond line",
      additional_kwargs: { display_text: "Clean title\nsecond line" },
    },
  ] as unknown as Message[];
  expect(titleFromMessages(msgs)).toBe("Clean title");
});

it("extractAnalyzedNodes and analyzedNodesWithDigest merge digest and live platform_action messages", () => {
  const live = [
    {
      id: "pa-1",
      type: "human",
      content: "[User action] Analyze button on node n-live (toppic, COMPLETED).",
      additional_kwargs: {
        platform_action: { kind: "analyze_node", node_id: "n-live", tool: "toppic", status: "COMPLETED" },
        display_text: "分析节点结果",
        origin: "user_action",
      },
    },
    {
      id: "pa-other",
      type: "human",
      content: "[User action] Other",
      additional_kwargs: {
        platform_action: { kind: "other_kind", node_id: "n-skip" },
      },
    },
  ] as unknown as Message[];

  expect(extractAnalyzedNodes(live)).toEqual(["n-live"]);
  const digest = normalizeDigest({ analyzed_nodes: ["n-digest", "n-live", 42, ""] });
  expect(digest?.analyzed_nodes).toEqual(["n-digest", "n-live"]);
  expect(Array.from(analyzedNodesWithDigest(digest, live))).toEqual(["n-digest", "n-live"]);
});

it("titleFromMessages skips platform_context objects including empty dict and keeps malformed values", () => {
  const withPlatformContext = [
    {
      id: "ctx-1",
      type: "human",
      content: "[平台上下文，非用户输入]\ngoal summary",
      additional_kwargs: { platform_context: { v: 1, items: ["goal"] } },
    },
    {
      id: "ctx-empty",
      type: "human",
      content: "[平台上下文，非用户输入]\nempty dict context",
      additional_kwargs: { platform_context: {} },
    },
    {
      id: "h-visible",
      type: "human",
      content: "Real user question",
      additional_kwargs: {},
    },
  ] as unknown as Message[];
  expect(titleFromMessages(withPlatformContext)).toBe("Real user question");

  const onlyPlatformContext = withPlatformContext.slice(0, 2);
  expect(titleFromMessages(onlyPlatformContext)).toBe("");

  for (const malformed of [[], "raw-string", null]) {
    const msgs = [
      {
        id: "ctx-malformed",
        type: "human",
        content: "Malformed platform_context stays visible",
        additional_kwargs: { platform_context: malformed },
      },
    ] as unknown as Message[];
    expect(titleFromMessages(msgs)).toBe("Malformed platform_context stays visible");
  }
});
