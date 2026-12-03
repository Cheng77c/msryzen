// P3（长对话加载）：MessageList / AssistantMessage 的渲染输出与全量扫描次数。
// 快照在改造前生成，改造后必须逐字一致；扫描计数证明每次渲染对消息数组的读取
// 从 O(N²) 降到 O(N)。
import { cleanup, render, screen } from "@testing-library/react";
import type { Message } from "@langchain/langgraph-sdk";
import { afterEach, describe, expect, it, vi } from "vitest";

const state = vi.hoisted(() => ({
  messages: [] as unknown[],
  interrupt: undefined as unknown,
  metadata: undefined as unknown,
}));

vi.mock("@/providers/Stream", () => ({
  useStreamContext: () => ({
    messages: state.messages,
    values: { ui: [] },
    interrupt: state.interrupt,
    getMessagesMetadata: () => state.metadata,
    setBranch: () => {},
  }),
}));
vi.mock("nuqs", () => ({
  useQueryState: () => [false, () => {}],
  parseAsBoolean: { withDefault: () => ({}) },
}));
vi.mock("../agent-inbox", () => ({ ThreadView: () => null }));

import { ArtifactProvider } from "@/components/thread/artifact";
import { MessageList } from "./MessageList";

afterEach(() => { state.metadata = undefined; cleanup(); });

const human = (id: string, content: string) => ({ type: "human", id, content }) as Message;
const ai = (id: string, content: string, calls: [string, string][] = []) =>
  ({
    type: "ai",
    id,
    content,
    tool_calls: calls.map(([callId, name]) => ({
      id: callId,
      name,
      args: { path: `/w/${callId}` },
      type: "tool_call",
    })),
  }) as unknown as Message;
const tool = (id: string, callId: string, name: string, content = "ok") =>
  ({ type: "tool", id, tool_call_id: callId, name, content }) as unknown as Message;

function mount(items: Message[], full: Message[] = items, interrupt?: unknown) {
  state.messages = full;
  state.interrupt = interrupt;
  return render(
    <ArtifactProvider>
      <MessageList
        items={items}
        isLoading={false}
        firstTokenReceived
        handleRegenerate={() => {}}
      />
    </ArtifactProvider>,
  ).container.innerHTML;
}

const conversation = (): Message[] => [
  human("h1", "读一下文件"),
  ai("a1", "", [["c1", "read_file"]]),
  tool("t1", "c1", "read_file"),
  ai("a2", "我先看看", [["c2", "bash"]]),
  tool("t2", "c2", "bash", "done"),
  human("h2", "再来一次"),
  ai("a3", "好的，已完成"),
];

describe("MessageList 渲染输出（改造前后一致）", () => {
  it("只读示例保留历史内容并隐藏编辑与重新生成", () => {
    const messages = [human("h1", "原文"), ai("a1", "已完成")];
    state.messages = messages;
    state.interrupt = undefined;
    state.metadata = { firstSeenState: { parent_checkpoint: { checkpoint_id: "parent" } } };
    render(<ArtifactProvider><MessageList items={messages} isLoading={false} firstTokenReceived
      handleRegenerate={() => {}} readOnly /></ArtifactProvider>);
    expect(screen.getByText("原文")).toBeInTheDocument();
    expect(screen.getByText("已完成")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "编辑" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "重新生成" })).not.toBeInTheDocument();
  });

  it("工具调用 + 结果 + 最后一条 AI 消息", () => {
    expect(mount(conversation())).toMatchSnapshot();
  });

  it("通用中断挂在最后一条消息上", () => {
    expect(
      mount(conversation(), conversation(), { value: { question: "继续吗" } }),
    ).toMatchSnapshot();
  });

  it("参数审批中断：待批准的调用没有结果", () => {
    const msgs = [human("h1", "跑一下"), ai("a1", "", [["c1", "bash"]])];
    expect(
      mount(msgs, msgs, {
        value: { approval_id: "ap1", action: "run", tool_names: ["bash"] },
      }),
    ).toMatchSnapshot();
  });

  it("只有人类消息却有中断：没有消息可挂", () => {
    const msgs = [human("h1", "你好")];
    expect(mount(msgs, msgs, { value: { question: "继续吗" } })).toMatchSnapshot();
  });

  it("窗口起点正好切在调用与结果之间：结果的调用在窗口之外", () => {
    const full = conversation();
    expect(mount(full.slice(2), full)).toMatchSnapshot();
  });
});

function counted(n: number) {
  const base: Message[] = [];
  for (let i = 0; i < n; i++) {
    base.push(human(`h${i}`, `问题 ${i}`));
    base.push(ai(`a${i}`, i % 2 ? "看一下" : "", [[`c${i}`, "read_file"]]));
    base.push(tool(`t${i}`, `c${i}`, "read_file"));
  }
  base.push(ai("last", "全部完成"));
  let reads = 0;
  const proxy = new Proxy(base, {
    get(t, k, r) {
      if (typeof k === "string" && /^\d+$/.test(k)) reads++;
      return Reflect.get(t, k, r);
    },
  });
  return { proxy: proxy as Message[], reads: () => reads };
}

describe("每次渲染对消息数组的读取次数", () => {
  it("随消息数线性增长，而不是平方", () => {
    const run = (n: number) => {
      const { proxy, reads } = counted(n);
      mount(proxy, proxy);
      return reads();
    };
    const small = run(60);
    const large = run(120);
    console.log(`[scan-count] N=181 -> ${small}, N=361 -> ${large}, ratio ${(large / small).toFixed(2)}`);
    // 线性约 2 倍；平方约 4 倍。
    expect(large / small).toBeLessThan(2.6);
  }, 60_000);
});
