import type { Message } from "@langchain/langgraph-sdk";
import { describe, expect, it } from "vitest";

import { isHiddenMessage } from "./message-visibility";

describe("isHiddenMessage", () => {
  it("hides messages carrying additional_kwargs.skill_invocation even without a hidden id prefix", () => {
    const skillMsg = {
      type: "human",
      id: "plain-uuid-1234",
      content: "# TopPIC\n...",
      additional_kwargs: { skill_invocation: "toppic" },
    } as unknown as Message;

    expect(isHiddenMessage(skillMsg)).toBe(true);
  });

  it("hides do-not-render- prefixed messages and continuation notices", () => {
    const prefixedSkill = {
      type: "human",
      id: "do-not-render-skill-u1-toppic",
      content: "# TopPIC",
      additional_kwargs: { skill_invocation: "toppic" },
    } as unknown as Message;
    const continuationNotice = {
      type: "ai",
      id: "continuation-uuid",
      content: "Continue.",
      response_metadata: { task_continuation: 1 },
    } as unknown as Message;

    expect(isHiddenMessage(prefixedSkill)).toBe(true);
    expect(isHiddenMessage(continuationNotice)).toBe(true);
  });

  it("keeps ordinary human and ai messages visible", () => {
    const userMsg = { type: "human", id: "u1", content: "Run /toppic" } as Message;
    const aiMsg = { type: "ai", id: "a1", content: "Done." } as Message;

    expect(isHiddenMessage(userMsg)).toBe(false);
    expect(isHiddenMessage(aiMsg)).toBe(false);
  });

  it("hides human messages with plain-object platform_context including empty object", () => {
    const structuredCtx = {
      type: "human",
      id: "ctx-1",
      content: "[平台上下文，非用户输入]\ngoal summary",
      additional_kwargs: { platform_context: { v: 1, items: ["goal"] } },
    } as unknown as Message;
    const emptyCtx = {
      type: "human",
      id: "ctx-empty",
      content: "[平台上下文，非用户输入]\nempty",
      additional_kwargs: { platform_context: {} },
    } as unknown as Message;

    expect(isHiddenMessage(structuredCtx)).toBe(true);
    expect(isHiddenMessage(emptyCtx)).toBe(true);
  });

  it("does not hide non-human messages or malformed platform_context values", () => {
    const aiWithCtx = {
      type: "ai",
      id: "a-ctx",
      content: "Model reply",
      additional_kwargs: { platform_context: { v: 1, items: ["goal"] } },
    } as unknown as Message;
    expect(isHiddenMessage(aiWithCtx)).toBe(false);

    for (const malformed of [[], "invalid", null]) {
      const msg = {
        type: "human",
        id: "ctx-bad",
        content: "User text",
        additional_kwargs: { platform_context: malformed },
      } as unknown as Message;
      expect(isHiddenMessage(msg)).toBe(false);
    }
  });
});
