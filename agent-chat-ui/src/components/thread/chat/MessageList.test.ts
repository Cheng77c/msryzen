// 连续的同一条模型报错只画第一条（cai2019 BU：限流一小时，7 条一模一样的
// 「请求过多」连成一串）；之后已恢复出正常回复的报错不画。
import type { Message } from "@langchain/langgraph-sdk";
import { describe, expect, it, vi } from "vitest";

vi.mock("@/providers/Stream", () => ({ useStreamContext: () => ({}) }));

import { dropRepeatedModelErrors } from "./MessageList";

const err = (id: string, content = "模型服务当前请求过多，请稍后重试。") =>
  ({ type: "ai", id, content, response_metadata: { llm_error: "RateLimitError" } }) as unknown as Message;

describe("dropRepeatedModelErrors", () => {
  it("keeps the first of a trailing run of identical model errors", () => {
    const out = dropRepeatedModelErrors([
      { type: "human", id: "h", content: "go" } as Message,
      err("e1"), err("e2"), err("e3"),
    ]);
    expect(out.map((m) => m.id)).toEqual(["h", "e1"]);
  });

  it("drops errors the run recovered from (a normal reply follows)", () => {
    const out = dropRepeatedModelErrors([
      { type: "human", id: "h", content: "go" } as Message,
      err("e1"), err("e2"),
      { type: "ai", id: "a", content: "done" } as Message,
    ]);
    expect(out.map((m) => m.id)).toEqual(["h", "a"]);
  });

  it("keeps trailing errors that differ", () => {
    const out = dropRepeatedModelErrors([
      { type: "ai", id: "a", content: "ok" } as Message,
      err("e1"),
      err("e2", "模型服务暂时不可用。"),
    ]);
    expect(out.map((m) => m.id)).toEqual(["a", "e1", "e2"]);
  });
});
