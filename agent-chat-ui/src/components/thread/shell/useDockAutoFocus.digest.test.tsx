/** 自动聚焦只扫摘要没覆盖的直播尾部：旧结果不再被当成「本会话新出现」。 */
import type { Message } from "@langchain/langgraph-sdk";
import { renderHook } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

vi.mock("@/lib/sweep-api", () => ({ listSweeps: () => Promise.resolve([]) }));

import { liveSinceDigest, normalizeDigest } from "@/lib/thread-digest";

import { useDockAutoFocus } from "./useDockAutoFocus";

const draft = (id: string): Message =>
  ({
    id,
    type: "tool",
    name: "update_draft_dag",
    content: JSON.stringify({ ok: true, kind: "draft_update", data: { panel: "bottom-up", step_count: 3 } }),
  }) as unknown as Message;
const human = (id: string): Message => ({ id, type: "human", content: "x" }) as Message;

function run(messages: Message[]) {
  const openTab = vi.fn();
  renderHook(() =>
    useDockAutoFocus({
      threadId: "t",
      trees: [],
      messages,
      hasUserSubmittedRef: { current: true },
      dock: { openTab, userSwitched: false, open: false, activeId: null } as never,
    }),
  );
  return openTab;
}

describe("useDockAutoFocus 配合摘要", () => {
  const all = [human("h"), draft("old"), human("h2"), draft("new")];
  const digest = normalizeDigest({ total: 3, last_message_id: "h2" });

  it("旧草稿结果在摘要覆盖范围内：不再自动打开", () => {
    const before = all.slice(0, 3);
    expect(run(before)).toHaveBeenCalledWith("workbench"); // 旧行为：全量一扫就开
    expect(run(liveSinceDigest(digest, before))).not.toHaveBeenCalled();
  });

  it("摘要之后新出现的草稿结果：照常打开（与全量旧行为一致）", () => {
    expect(run(all)).toHaveBeenCalledWith("workbench");
    expect(run(liveSinceDigest(digest, all))).toHaveBeenCalledWith("workbench");
  });
});
