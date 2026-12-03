import { cleanup, render, screen } from "@testing-library/react";
import type { AIMessage, Message, ToolMessage } from "@langchain/langgraph-sdk";
import { afterEach, describe, expect, it, vi } from "vitest";

const state = vi.hoisted(() => ({
  messages: [] as unknown[],
}));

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
import { LANG_STORAGE_KEY, LangProvider } from "@/i18n";
import { MessageList } from "./MessageList";

afterEach(() => {
  cleanup();
  window.localStorage.clear();
  state.messages = [];
});

const human = (
  id: string,
  content: string,
  additionalKwargs?: Record<string, unknown>,
): Message =>
  ({
    type: "human",
    id,
    content,
    ...(additionalKwargs ? { additional_kwargs: additionalKwargs } : {}),
  }) as unknown as Message;

const ai = (id: string, content: string, calls: [string, string][] = []): AIMessage =>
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
  }) as unknown as AIMessage;

const tool = (id: string, callId: string, name: string): ToolMessage =>
  ({ type: "tool", id, tool_call_id: callId, name, content: "ok" }) as unknown as ToolMessage;

function mount(items: Message[], isLoading = false, firstTokenReceived = true) {
  window.localStorage.setItem(LANG_STORAGE_KEY, "zh");
  state.messages = items;
  return render(
    <LangProvider>
      <ArtifactProvider>
        <MessageList
          items={items}
          isLoading={isLoading}
          firstTokenReceived={firstTokenReceived}
          handleRegenerate={() => {}}
        />
      </ArtifactProvider>
    </LangProvider>,
  );
}

describe("MessageList platform_context hiding (L4 §5.3, attack B6)", () => {
  it("hides platform_context turn blocks without splitting activity segments", () => {
    const items: Message[] = [
      human("ctx-lead", "[平台上下文，非用户输入]\nInitial context", {
        platform_context: { v: 1, items: ["goal"] },
      }),
      human("h-1", "Run tools"),
      ai("a-1", "", [["c-1", "bash"]]),
      tool("t-1", "c-1", "bash"),
      human("ctx-mid", "[平台上下文，非用户输入]\nMid-turn delta", {
        platform_context: {},
      }),
      ai("a-2", "", [["c-2", "read_file"]]),
      tool("t-2", "c-2", "read_file"),
      ai("a-3", "All done."),
    ];

    mount(items);

    expect(screen.queryByText(/Initial context/)).not.toBeInTheDocument();
    expect(screen.queryByText(/Mid-turn delta/)).not.toBeInTheDocument();
    expect(screen.getByText("Run tools")).toBeInTheDocument();
    expect(screen.getByText("All done.")).toBeInTheDocument();
    expect(screen.getAllByTestId("activity-segment")).toHaveLength(1);
  });

  it("keeps loading state on the last AI message when a platform_context message trails", () => {
    const items: Message[] = [
      human("h-1", "Summarize"),
      ai("a-1", "Streaming reply"),
      human("ctx-tail", "[平台上下文，非用户输入]\nTrailing block", {
        platform_context: { v: 1, items: ["workspace"] },
      }),
    ];

    mount(items, true, true);

    expect(screen.queryByText(/Trailing block/)).not.toBeInTheDocument();
    expect(screen.getByText("Streaming reply")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "重新生成" })).not.toBeInTheDocument();
    expect(screen.queryByRole("status")).not.toBeInTheDocument();
  });

  it.each([
    { label: "array", value: [] },
    { label: "string", value: "invalid" },
    { label: "null", value: null },
  ])("renders human message when platform_context is malformed ($label)", ({ label, value }) => {
    const items: Message[] = [
      human("ctx-bad", `Malformed context (${label})`, {
        platform_context: value,
      }),
    ];

    mount(items);

    expect(screen.getByText(`Malformed context (${label})`)).toBeInTheDocument();
  });
});
