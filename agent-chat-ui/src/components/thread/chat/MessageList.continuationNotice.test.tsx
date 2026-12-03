// 续跑通知是写给模型的内部消息，不作为回复显示：新消息靠 do-not-render- id，旧版本写入的（普通 uuid id）
// 靠 response_metadata.task_continuation 结构化标记识别；不按文字内容匹配。
import { cleanup, render, screen } from "@testing-library/react";
import type { Message } from "@langchain/langgraph-sdk";
import { afterEach, describe, expect, it, vi } from "vitest";

const state = vi.hoisted(() => ({ messages: [] as unknown[] }));

vi.mock("@/providers/Stream", () => ({
  useStreamContext: () => ({
    messages: state.messages,
    values: { ui: [] },
    interrupt: undefined,
    getMessagesMetadata: () => undefined,
    setBranch: () => {},
  }),
}));
vi.mock("nuqs", () => ({
  useQueryState: () => [false, () => {}],
  parseAsBoolean: { withDefault: () => ({}) },
}));
vi.mock("../agent-inbox", () => ({ ThreadView: () => null }));

import { ArtifactProvider } from "@/components/thread/artifact";
import { LangProvider, LANG_STORAGE_KEY } from "@/i18n";
import { MessageList } from "./MessageList";

afterEach(() => { cleanup(); window.localStorage.clear(); });

const human = (id: string, content: string) => ({ type: "human", id, content }) as Message;
const ai = (id: string, content: string, meta?: Record<string, unknown>) =>
  ({ type: "ai", id, content, tool_calls: [], response_metadata: meta }) as unknown as Message;

function mount(items: Message[]) {
  window.localStorage.setItem(LANG_STORAGE_KEY, "zh");
  state.messages = items;
  return render(
    <LangProvider>
      <ArtifactProvider>
        <MessageList items={items} isLoading={false} firstTokenReceived handleRegenerate={() => {}} />
      </ArtifactProvider>
    </LangProvider>,
  );
}

describe("续跑通知不显示", () => {
  it("旧会话：普通 uuid id + task_continuation 序号 → 不渲染", () => {
    mount([human("h", "跑"), ai("5f0e7c3a-1", "内部通知甲", { task_continuation: 1 }), ai("a", "最终回复")]);
    expect(screen.queryByText("内部通知甲")).not.toBeInTheDocument();
    expect(screen.getByText("最终回复")).toBeInTheDocument();
  });

  it("新会话：do-not-render- id → 不渲染", () => {
    mount([human("h", "跑"), ai("do-not-render-task-continuation-x", "内部通知乙", { task_continuation: 2 }), ai("a", "最终回复")]);
    expect(screen.queryByText("内部通知乙")).not.toBeInTheDocument();
  });

  it("无标记的普通 AI 消息：渲染不变（含文字与通知相同的情形，不按文字匹配）", () => {
    mount([human("h", "跑"), ai("a1", "Continuing the unfinished task (1/3)."), ai("a2", "普通回复")]);
    expect(screen.getByText("Continuing the unfinished task (1/3).")).toBeInTheDocument();
    expect(screen.getByText("普通回复")).toBeInTheDocument();
  });

  it("未经核实提示（task_continuation_stopped，无续跑序号）仍可见", () => {
    mount([human("h", "跑"), ai("u1", "未经核实正文", { task_continuation_stopped: "unverified", reason_code: "x" })]);
    expect(screen.getByText("未经核实正文")).toBeInTheDocument();
  });
});
