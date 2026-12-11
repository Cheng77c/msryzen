import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Message } from "@langchain/langgraph-sdk";
import {
  loadRegistry,
  resetToolRegistry,
  type RegistryTool,
} from "@/lib/tool-registry/registry";

const { submit, setBranch, toastError } = vi.hoisted(() => ({
  submit: vi.fn(),
  setBranch: vi.fn(),
  toastError: vi.fn(),
}));

let metadata: Record<string, unknown> | undefined;

vi.mock("@/providers/Stream", () => ({
  useStreamContext: () => ({
    submit,
    setBranch,
    getMessagesMetadata: () => metadata,
  }),
}));

vi.mock("sonner", () => ({ toast: { error: toastError } }));

import { HumanMessage } from "./human";

function humanMessage(): Message {
  return { type: "human", id: "m1", content: "原文" } as Message;
}

function withParent() {
  return {
    branch: undefined,
    branchOptions: undefined,
    firstSeenState: {
      parent_checkpoint: { checkpoint_id: "ckpt-parent" },
      values: { messages: [{ type: "human", id: "m1", content: "原文" }] },
    },
  };
}

beforeEach(() => {
  submit.mockClear();
  setBranch.mockClear();
  toastError.mockClear();
  metadata = withParent();
});

describe("HumanMessage 编辑提交", () => {
  it("只读示例保留消息，隐藏编辑入口", () => {
    render(<HumanMessage message={humanMessage()} isLoading={false} readOnly />);
    expect(screen.getByText("原文")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "编辑" })).not.toBeInTheDocument();
  });

  it("父 checkpoint 在时，从该 checkpoint 分叉重跑", () => {
    render(
      <HumanMessage
        message={humanMessage()}
        isLoading={false}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "编辑" }));
    fireEvent.change(screen.getByRole("textbox"), {
      target: { value: "改过的" },
    });
    fireEvent.click(screen.getByRole("button", { name: "发送" }));

    expect(submit).toHaveBeenCalledTimes(1);
    expect(submit.mock.calls[0][1].checkpoint).toEqual({
      checkpoint_id: "ckpt-parent",
    });
    expect(toastError).not.toHaveBeenCalled();
  });

  it("父 checkpoint 缺失时拒绝提交，不把编辑变成末尾追加", () => {
    // 进入编辑态时还能分叉，提交前这条消息已滑出已加载的历史窗口。
    const { rerender } = render(
      <HumanMessage
        message={humanMessage()}
        isLoading={false}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: "编辑" }));

    metadata = { firstSeenState: { parent_checkpoint: undefined } };
    rerender(
      <HumanMessage
        message={humanMessage()}
        isLoading={false}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "发送" }));

    // checkpoint: undefined 不是"就地编辑"，而是"从线程末尾跑"——
    // 那会静默追加一条新消息、把对话复制一遍。
    expect(submit).not.toHaveBeenCalled();
    expect(toastError).toHaveBeenCalledTimes(1);
    // 编辑器保持打开，用户刚打的字不丢。
    expect(screen.getByRole("textbox")).toBeInTheDocument();
  });

  it("returns null when message carries additional_kwargs.skill_invocation", () => {
    const skillMessage = {
      type: "human",
      id: "plain-skill-id",
      content: "# TopPIC\n\nSecret card body",
      additional_kwargs: { skill_invocation: "toppic" },
    } as unknown as Message;

    const { container } = render(
      <HumanMessage message={skillMessage} isLoading={false} />,
    );

    expect(container.firstChild).toBeNull();
    expect(screen.queryByText(/Secret card body/)).not.toBeInTheDocument();
  });

  it("renders node_context pill and display_text without regex fallback", () => {
    const msg = {
      type: "human",
      id: "m-node",
      content: "[context: user selected node deadbeef-1234 (toppic, COMPLETED)]\nSummarize hits",
      additional_kwargs: {
        node_context: { node_id: "deadbeef-1234", tool: "toppic", status: "COMPLETED" },
        display_text: "Summarize hits",
      },
    } as unknown as Message;

    render(<HumanMessage message={msg} isLoading={false} />);
    expect(screen.getByText("Summarize hits")).toBeInTheDocument();
    expect(screen.queryByText(/\[context:/)).not.toBeInTheDocument();
    expect(screen.getByText(/deadbeef/)).toBeInTheDocument();

    const legacyWithoutStructured = {
      type: "human",
      id: "m-no-struct",
      content: "[context: user selected node deadbeef-1234 (toppic, COMPLETED)]\nRaw body",
    } as unknown as Message;
    cleanup();
    render(<HumanMessage message={legacyWithoutStructured} isLoading={false} />);
    expect(screen.getByText(/\[context: user selected node/)).toBeInTheDocument();
  });

  it("renders upload_refs chips and suppresses empty bubble when display_text is empty", () => {
    const msg = {
      type: "human",
      id: "m-up",
      content: [
        {
          type: "text",
          text: "Uploaded mass spectrometry file available on the server.\nFilename: a.mzML\nPath: data/a.mzML\nUse this path only if it is the file the user is referring to.",
        },
      ],
      additional_kwargs: {
        upload_refs: [{ filename: "a.mzML", rel_path: "data/a.mzML" }],
        display_text: "",
      },
    } as unknown as Message;

    const { container } = render(<HumanMessage message={msg} isLoading={false} />);
    expect(screen.getByText("a.mzML")).toBeInTheDocument();
    expect(screen.queryByText(/Uploaded mass spectrometry file/)).not.toBeInTheDocument();
    expect(container.querySelector("p")).toBeNull();
  });

  it("renders platform_action as an action pill without a user bubble", () => {
    const msg = {
      type: "human",
      id: "m-pa",
      content: "[User action] Analyze button on node deadbeef-1234 (toppic, COMPLETED). Analyze this node's results.",
      additional_kwargs: {
        platform_action: {
          kind: "analyze_node",
          node_id: "deadbeef-1234",
          tool: "toppic",
          status: "COMPLETED",
        },
        display_text: "分析节点结果",
        origin: "user_action",
      },
    } as unknown as Message;

    const { container } = render(<HumanMessage message={msg} isLoading={false} />);
    const pill = screen.getByTestId("platform-action-pill");
    expect(pill).toHaveTextContent("分析节点结果");
    expect(pill).toHaveTextContent("deadbeef");
    expect(container.querySelector("p")).toBeNull();
    expect(screen.queryByText(/\[User action\]/)).not.toBeInTheDocument();
  });

  describe("reactive tool labels inside memoized HumanMessage", () => {
    afterEach(() => {
      cleanup();
      resetToolRegistry();
      vi.unstubAllGlobals();
    });

    it("updates node_context and platform_action tool labels when registry loads without prop changes", async () => {
      const tools: RegistryTool[] = [
        {
          name: "msconvert",
          label: "MSConvert",
          summary: "",
          family: ["convert"],
          version: "1",
          origin: "builtin",
          available: true,
          unavailable_reason: null,
          multi_parent: "single",
          inputs: [],
          outputs: [],
        },
        {
          name: "toppic",
          label: "TopPIC",
          summary: "",
          family: ["top-down"],
          version: "1",
          origin: "builtin",
          available: true,
          unavailable_reason: null,
          multi_parent: "single",
          inputs: [],
          outputs: [],
        },
      ];
      vi.stubGlobal(
        "fetch",
        vi.fn(async (input: RequestInfo | URL) =>
          /\/api\/tools(\?|$)/.test(String(input))
            ? ({ ok: true, json: async () => ({ rev: "r1", tools, invalid: [] }) } as Response)
            : ({ ok: false, status: 404 } as Response),
        ),
      );

      const nodeMsg = {
        type: "human",
        id: "m-node-reactive",
        content: "Check output",
        additional_kwargs: {
          node_context: { node_id: "abcd1234-9999", tool: "msconvert", status: "COMPLETED" },
          display_text: "Check output",
        },
      } as unknown as Message;

      const actionMsg = {
        type: "human",
        id: "m-action-reactive",
        content: "[User action]",
        additional_kwargs: {
          platform_action: {
            kind: "analyze_node",
            node_id: "deadbeef-1234",
            tool: "toppic",
            status: "COMPLETED",
          },
          display_text: "分析节点结果",
        },
      } as unknown as Message;

      const { rerender } = render(
        <>
          <HumanMessage message={nodeMsg} isLoading={false} />
          <HumanMessage message={actionMsg} isLoading={false} />
        </>,
      );

      expect(screen.getByText(/msconvert/)).toBeInTheDocument();
      expect(screen.getByTestId("platform-action-pill")).toHaveTextContent("toppic");

      await act(() => loadRegistry("t1"));
      // Re-render parent with identical message refs: memo must not hold stale raw ids.
      rerender(
        <>
          <HumanMessage message={nodeMsg} isLoading={false} />
          <HumanMessage message={actionMsg} isLoading={false} />
        </>,
      );

      expect(screen.getByText(/MSConvert/)).toBeInTheDocument();
      expect(screen.getByTestId("platform-action-pill")).toHaveTextContent("TopPIC");
    });
  });
});
