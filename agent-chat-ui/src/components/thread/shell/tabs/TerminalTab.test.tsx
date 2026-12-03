/**
 * 终端标签页：只读展示、多会话次级选择器、选中项进 URL 深链。
 *
 * 「切走再切回会话仍在」这条不在这里测：本标签页的数据源是消息流，不是组件内
 * 部状态，所以它在前端层面天然成立（重挂一次照样算得出同一份会话）。要测的是
 * 浏览器里的保活与滚动位置，归 e2e。
 */
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import type { Message } from "@langchain/langgraph-sdk";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { DockTabProps } from "../dock-types";
import { TerminalTab } from "./TerminalTab";

const stream = vi.hoisted(() => ({ messages: [] as unknown[] }));
vi.mock("@/providers/Stream", () => ({ useStreamContext: () => stream }));

function props(over: Partial<DockTabProps> = {}): DockTabProps {
  return {
    threadId: "t1",
    workspace: "/ws",
    active: true,
    params: {},
    setParams: () => {},
    requestFocus: () => {},
    insertIntoComposer: () => {},
    closeDock: () => {},
    ...over,
  };
}

function session(id: string, command: string, callId: string): Message[] {
  return [
    {
      id: `ai-${callId}`,
      type: "ai",
      content: "",
      tool_calls: [
        { name: "terminal", args: { action: "open", command }, id: callId, type: "tool_call" },
      ],
    },
    {
      id: `tool-${callId}`,
      type: "tool",
      name: "terminal",
      tool_call_id: callId,
      content: `[terminal ${id} 已启动: ${command}]\nready-${id}`,
    },
  ] as unknown as Message[];
}

const fetchMock = vi.fn();

function historyPage(messages: Message[], extra: Record<string, unknown> = {}) {
  return {
    ok: true,
    status: 200,
    json: async () => ({ messages, next_before: null, has_more: false, total: messages.length, ...extra }),
  };
}

beforeEach(() => {
  stream.messages = [];
  // 终端标签打开时会懒加载历史；默认让它「没有更多历史」，各用例按需覆盖。
  fetchMock.mockReset();
  fetchMock.mockResolvedValue(historyPage([]));
  vi.stubGlobal("fetch", fetchMock);
  // jsdom 没有 `scrollIntoView`，而复用的 `LogTerminal` 挂载即调用它。
  // 它不在本轨道可改范围内，所以在测试这边补一个空实现。
  Element.prototype.scrollIntoView = vi.fn();
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("TerminalTab", () => {
  it("没有会话时给一句说明（历史取回来是空的之后）", async () => {
    render(<TerminalTab {...props()} />);
    expect(await screen.findByTestId("terminal-empty")).toBeInTheDocument();
  });

  it("历史还在路上、直播里又没有会话时，先说正在加载而不是「没有会话」", () => {
    fetchMock.mockReturnValue(new Promise(() => {}));
    render(<TerminalTab {...props()} />);
    expect(screen.getByTestId("terminal-loading")).toBeInTheDocument();
    expect(screen.queryByTestId("terminal-empty")).toBeNull();
  });

  it("展示会话的命令、状态与输出，并说明是只读的", () => {
    stream.messages = session("t-aaaa1111", "python3 -i", "c1");
    render(<TerminalTab {...props()} />);
    expect(screen.getByTestId("terminal-header")).toHaveAttribute(
      "data-state",
      "open",
    );
    expect(screen.getByText("python3 -i")).toBeInTheDocument();
    expect(screen.getByText(/ready-t-aaaa1111/)).toBeInTheDocument();
    expect(
      screen.getByText(/只读展示 agent 的会话/),
    ).toBeInTheDocument();
  });

  it("只有一个会话时不显示次级选择器", () => {
    stream.messages = session("t-aaaa1111", "bash", "c1");
    render(<TerminalTab {...props()} />);
    expect(screen.queryByRole("tablist")).toBeNull();
  });

  it("多会话用标签内的次级选择器，点选写进深链参数", () => {
    stream.messages = [
      ...session("t-1111aaaa", "bash", "c1"),
      ...session("t-2222bbbb", "sqlite3 x.db", "c2"),
    ];
    const setParams = vi.fn();
    render(<TerminalTab {...props({ setParams })} />);

    expect(screen.getByRole("tablist")).toBeInTheDocument();
    // 默认停在最近用过的那个。
    expect(screen.getByTestId("terminal-header").textContent).toContain(
      "t-2222bbbb",
    );

    fireEvent.click(screen.getByTestId("terminal-session-t-1111aaaa"));
    expect(setParams).toHaveBeenCalledWith({ session: "t-1111aaaa" });
  });

  it("深链指定哪个就显示哪个", () => {
    stream.messages = [
      ...session("t-1111aaaa", "bash", "c1"),
      ...session("t-2222bbbb", "sqlite3 x.db", "c2"),
    ];
    render(<TerminalTab {...props({ params: { session: "t-1111aaaa" } })} />);
    expect(screen.getByTestId("terminal-header").textContent).toContain(
      "t-1111aaaa",
    );
  });

  it("深链指的会话不存在时退回最近那个，而不是渲染空白", () => {
    stream.messages = session("t-aaaa1111", "bash", "c1");
    render(<TerminalTab {...props({ params: { session: "t-gone0000" } })} />);
    expect(screen.getByTestId("terminal-header").textContent).toContain(
      "t-aaaa1111",
    );
  });

  it("会话已关闭时状态跟着变，并且不再提示「以下次读取为准」", () => {
    stream.messages = [
      ...session("t-aaaa1111", "bash", "c1"),
      {
        id: "ai-c2",
        type: "ai",
        content: "",
        tool_calls: [
          {
            name: "terminal",
            args: { action: "close", session_id: "t-aaaa1111" },
            id: "c2",
            type: "tool_call",
          },
        ],
      },
      {
        id: "tool-c2",
        type: "tool",
        name: "terminal",
        tool_call_id: "c2",
        content: "[terminal t-aaaa1111 已关闭（退出码 0）]",
      },
    ] as unknown as Message[];
    render(<TerminalTab {...props()} />);
    expect(screen.getByTestId("terminal-header")).toHaveAttribute(
      "data-state",
      "closed",
    );
    expect(screen.queryByText(/以 agent 的下一次读取为准/)).toBeNull();
  });

  describe("历史懒加载（GET /thread-messages?tool=terminal）", () => {
    it("打开标签才请求，带上工具名与线程，取回的历史被画出来", async () => {
      fetchMock.mockResolvedValue(historyPage(session("t-0a0a0a0a", "make", "c1")));
      render(<TerminalTab {...props()} />);
      expect(await screen.findByText(/ready-t-0a0a0a0a/)).toBeInTheDocument();
      expect(fetchMock).toHaveBeenCalledTimes(1);
      const url = String(fetchMock.mock.calls[0][0]);
      expect(url).toContain("/thread-messages?thread_id=t1");
      expect(url).toContain("tool=terminal");
    });

    it("标签没激活时不请求", () => {
      render(<TerminalTab {...props({ active: false })} />);
      expect(fetchMock).not.toHaveBeenCalled();
    });

    it("历史多页时顺着游标取完，并按时间正序拼回", async () => {
      fetchMock
        .mockResolvedValueOnce(
          historyPage(session("t-1b1b1b1b", "bash", "c2"), { has_more: true, next_before: "ai-c2" }),
        )
        .mockResolvedValueOnce(historyPage(session("t-0a0a0a0a", "make", "c1")));
      render(<TerminalTab {...props()} />);
      expect(await screen.findByRole("tablist")).toBeInTheDocument();
      expect(String(fetchMock.mock.calls[1][0])).toContain("before=ai-c2");
      // 最近用过的在前、默认选中它。
      expect(screen.getByTestId("terminal-header").textContent).toContain("t-1b1b1b1b");
    });

    it("直播消息接在历史之后，同一条以直播为准", async () => {
      fetchMock.mockResolvedValue(historyPage(session("t-aaaa1111", "bash", "c1")));
      stream.messages = [
        ...session("t-aaaa1111", "bash", "c1"),
        ...session("t-bbbb2222", "sqlite3", "c2"),
      ];
      render(<TerminalTab {...props({ params: { session: "t-aaaa1111" } })} />);
      await waitFor(() => expect(fetchMock).toHaveBeenCalled());
      // 让历史的 Promise 链走完、状态落地，再断言合并后的结果。
      await act(async () => {
        await new Promise((resolve) => setTimeout(resolve, 0));
      });
      expect(screen.getByTestId("terminal-session-t-aaaa1111")).toBeInTheDocument();
      expect(screen.getByTestId("terminal-session-t-bbbb2222")).toBeInTheDocument();
      // 重复的那条没有让输出翻倍。
      expect(screen.getAllByText(/ready-t-aaaa1111/)).toHaveLength(1);
    });

    it("501 或出错时退回只用直播消息", async () => {
      fetchMock.mockResolvedValue({ ok: false, status: 501, json: async () => ({ error: "unsupported" }) });
      stream.messages = session("t-1e1e1e1e", "bash", "c1");
      render(<TerminalTab {...props()} />);
      await waitFor(() => expect(fetchMock).toHaveBeenCalled());
      expect(await screen.findByText(/ready-t-1e1e1e1e/)).toBeInTheDocument();
      fetchMock.mockClear();
      cleanup();
      fetchMock.mockRejectedValue(new Error("down"));
      render(<TerminalTab {...props()} />);
      expect(await screen.findByText(/ready-t-1e1e1e1e/)).toBeInTheDocument();
    });

    it("同一线程只取一次，重渲染不重取", async () => {
      const view = render(<TerminalTab {...props()} />);
      await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));
      view.rerender(<TerminalTab {...props({ params: { session: "x" } })} />);
      await waitFor(() => expect(screen.getByTestId("terminal-empty")).toBeInTheDocument());
      expect(fetchMock).toHaveBeenCalledTimes(1);
    });
  });
});
