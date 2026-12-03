/** 坞标签的角标 / 可见性：摘要 ⊕ 直播尾部 与 全量旧计算 对拍。 */
import type { Message } from "@langchain/langgraph-sdk";
import { describe, expect, it } from "vitest";

import { normalizeDigest } from "@/lib/thread-digest";

import { collectArtifacts } from "../messages/artifacts/lib/collect-artifacts";
import { DOCK_TABS } from "./dock-registry";
import type { DockTabContext } from "./dock-types";

const tool = (id: string, name: string, body: unknown): Message =>
  ({ id, type: "tool", name, tool_call_id: id, content: JSON.stringify(body) }) as Message;
const art = (id: string, aid: string, v: number) =>
  tool(id, "write_artifact", { data: { artifact_id: aid, version: v, title: aid, kind: "markdown", mime: "text/markdown", bytes: 1, sha256: "s", url: "/a" } });

const all: Message[] = [
  { id: "h", type: "human", content: "hi" } as Message,
  art("t1", "a", 1),
  tool("t2", "terminal", {}),
  art("t3", "b", 1),
  tool("t4", "update_plan", {}),
  art("t5", "a", 2),
];
const tab = (id: string) => DOCK_TABS.find((t) => t.id === id)!;
const ctx = (messages: Message[], digest: DockTabContext["digest"]): DockTabContext => ({
  threadId: "t",
  workspace: null,
  messages,
  digest,
  trees: [],
  runningCount: 0,
  runningSweepCount: 0,
  outstandingPlanCount: 0,
});

describe("dock-registry 摘要对拍", () => {
  const prefix = all.slice(0, 5);
  const digest = normalizeDigest({
    total: prefix.length,
    last_message_id: "t4",
    artifacts: collectArtifacts(prefix),
    has_terminal: true,
    has_plan_result: true,
  });
  const full = ctx(all, null);

  it.each([
    ["尾部只剩最后一条", all.slice(5)],
    ["尾部重叠", all.slice(3)],
    ["全量", all],
  ])("产物角标 / 终端 / 计划可见：%s", (_n, live) => {
    const withDigest = ctx(live as Message[], digest);
    expect(tab("artifacts").badge!(withDigest)).toBe(tab("artifacts").badge!(full));
    expect(tab("terminal").visible(withDigest)).toBe(tab("terminal").visible(full));
    expect(tab("plan").visible(withDigest)).toBe(tab("plan").visible(full));
    expect(tab("artifacts").badge!(withDigest)).toBe(2);
  });

  it("没有摘要（开关关）：与只读 messages 的旧行为一致", () => {
    expect(tab("artifacts").badge!(ctx(all, undefined))).toBe(2);
    expect(tab("terminal").visible(ctx(all.slice(3), null))).toBe(false);
  });
});
