// Design tab-session-naming-a §4.2–4.3: one title for sidebar, chat header, browser tab and notices.
import { afterEach, describe, expect, it, vi } from "vitest";

import {
  __resetTitleOverrides,
  checkRename,
  firstLineTitle,
  getTitleOverride,
  pickTitle,
  readStoredTitle,
  regenerateThreadTitle,
  renameThread,
} from "./session-title";

afterEach(() => {
  __resetTitleOverrides();
  vi.unstubAllGlobals();
});

describe("pickTitle: user > model > first line", () => {
  const user = { title: "我的名字", title_by: "user" as const };
  const model = { title: "模型标题", title_by: "model" as const };
  it("user beats model", () => expect(pickTitle([model, user], "原文")).toBe("我的名字"));
  it("model beats the first line", () => expect(pickTitle([model], "原文")).toBe("模型标题"));
  it("nothing stored: the first line", () => expect(pickTitle([null, undefined], "第一行\n第二行")).toBe("第一行"));
});

describe("firstLineTitle", () => {
  it("first non-empty line, at most 60 characters", () => {
    expect(firstLineTitle("\n  \n  你好  \n第二行")).toBe("你好");
    expect([...firstLineTitle("字".repeat(100))]).toHaveLength(60);
  });
});

describe("readStoredTitle", () => {
  it("needs both a title and a known title_by", () => {
    expect(readStoredTitle({ title: "t", title_by: "model" })).toEqual({ title: "t", title_by: "model" });
    expect(readStoredTitle({ title: "t" })).toBeNull();
    expect(readStoredTitle({ title: "t", title_by: "robot" })).toBeNull();
    expect(readStoredTitle({ title: "  ", title_by: "user" })).toBeNull();
    expect(readStoredTitle(null)).toBeNull();
  });
});

describe("checkRename: 1–80 characters, clearing revokes", () => {
  it("accepts a normal name, trimmed", () => expect(checkRename("  谱库迁移  ")).toEqual({ ok: true, title: "谱库迁移" }));
  it("empty or whitespace revokes", () => {
    expect(checkRename("")).toEqual({ ok: true, title: null });
    expect(checkRename("   ")).toEqual({ ok: true, title: null });
  });
  it("80 is the limit", () => {
    expect(checkRename("a".repeat(80)).ok).toBe(true);
    expect(checkRename("a".repeat(81)).ok).toBe(false);
  });
  it("control characters are dropped", () => expect(checkRename("a\u0007b\nc")).toEqual({ ok: true, title: "a b c" }));
});

describe("calls to the back end", () => {
  const stub = (body: unknown, ok = true) => {
    const f = vi.fn(async () => new Response(JSON.stringify(body), { status: ok ? 200 : 500 }));
    vi.stubGlobal("fetch", f);
    return f;
  };
  it("rename posts the title and records it as the user's", async () => {
    const f = stub({});
    await renameThread("th 1", "新名字");
    const [url, init] = f.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toMatch(/\/threads\/th%201\/title$/);
    expect(init.method).toBe("POST");
    expect(JSON.parse(String(init.body))).toEqual({ title: "新名字" });
    expect(getTitleOverride("th 1")).toEqual({ title: "新名字", title_by: "user" });
  });
  it("an empty title revokes: posts '' and drops the override to null", async () => {
    const f = stub({});
    await renameThread("t", "");
    expect(JSON.parse(String((f.mock.calls[0] as unknown as [string, RequestInit])[1].body))).toEqual({ title: "" });
    expect(getTitleOverride("t")).toBeNull();
  });
  it("a failed rename changes nothing", async () => {
    stub({}, false);
    await expect(renameThread("t", "x")).rejects.toThrow();
    expect(getTitleOverride("t")).toBeUndefined();
  });
  it("regenerate stores what the back end returns, as the model's", async () => {
    const f = stub({ title: "新生成", title_by: "model" });
    expect(await regenerateThreadTitle("t")).toEqual({ title: "新生成", title_by: "model" });
    expect((f.mock.calls[0] as unknown as [string])[0]).toMatch(/\/threads\/t\/title\/regenerate$/);
    expect(getTitleOverride("t")).toEqual({ title: "新生成", title_by: "model" });
  });
  it("regenerate with no usable answer keeps the old title", async () => {
    stub({});
    expect(await regenerateThreadTitle("t")).toBeNull();
    expect(getTitleOverride("t")).toBeUndefined();
  });
});

describe("persisted fallback title", () => {
  it("is available without messages and stays below model and user titles", () => {
    const fallback = readStoredTitle({ title: "首行标题", title_by: "fallback" });
    expect(fallback).toEqual({ title: "首行标题", title_by: "fallback" });
    expect(pickTitle([fallback], "")).toBe("首行标题");
    expect(pickTitle([fallback, { title: "模型标题", title_by: "model" }], "")).toBe("模型标题");
    expect(pickTitle([fallback, { title: "我的标题", title_by: "user" }], "")).toBe("我的标题");
  });
});
