import { fireEvent, render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { ArtifactProvider } from "@/components/thread/artifact";
import { MessageList } from "@/components/thread/chat/MessageList";

const state = vi.hoisted(() => ({
  messages: [
    {
      id: "a1",
      type: "ai",
      content: "",
      tool_calls: [
        {
          id: "call-1",
          name: "run_workflow",
          type: "tool_call",
          args: { action: "start" },
        },
      ],
    },
  ],
  selected: vi.fn(),
}));
vi.mock("@/providers/Stream", () => ({
  useStreamContext: () => ({
    messages: state.messages,
    values: { ui: [] },
    interrupt: undefined,
    getMessagesMetadata: () => ({
      firstSeenState: { parent_checkpoint: { checkpoint_id: "parent-1" } },
      branch: "branch-2",
      branchOptions: ["branch-1", "branch-2"],
    }),
    setBranch: state.selected,
  }),
}));
vi.mock("nuqs", () => ({
  useQueryState: () => [false, () => {}],
  parseAsBoolean: { withDefault: () => ({}) },
}));
vi.mock("@/components/thread/agent-inbox", () => ({ ThreadView: () => null }));

it("取消或失败后，最后一条只有工具调用的 AI 消息仍能重新生成并切换分支", () => {
  const retry = vi.fn();
  render(
    <ArtifactProvider>
      <MessageList
        items={state.messages as any}
        isLoading={false}
        firstTokenReceived
        handleRegenerate={retry}
      />
    </ArtifactProvider>,
  );
  fireEvent.click(screen.getByRole("button", { name: "重新生成" }));
  expect(retry).toHaveBeenCalledWith({ checkpoint_id: "parent-1" });
  expect(screen.getByText("2 / 2")).toBeInTheDocument();
});

it("只有工具调用的末尾消息保留分支切换入口", () => {
  state.selected.mockClear();
  render(
    <ArtifactProvider>
      <MessageList
        items={state.messages as any}
        isLoading={false}
        firstTokenReceived
        handleRegenerate={vi.fn()}
      />
    </ArtifactProvider>,
  );
  const branch = screen.getByText("2 / 2");
  expect(branch).toBeInTheDocument();
  fireEvent.click(branch.previousElementSibling!);
  expect(state.selected).toHaveBeenCalledWith("branch-1");
});
