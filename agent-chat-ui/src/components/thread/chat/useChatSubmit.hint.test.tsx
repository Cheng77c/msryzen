// P5-W2 (design 2.3a): the chat submit path puts the sending window's workbench view on the human message.
import { renderHook } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { publishHint } from "@/lib/workbench-view";
import { useChatSubmit } from "./useChatSubmit";

const stream = vi.hoisted(() => ({ messages: [] as unknown[], submit: vi.fn(), isLoading: false }));
vi.mock("@/providers/Stream", () => ({ useStreamContext: () => stream }));
vi.mock("@/providers/Thread", () => ({ useThreads: () => ({ surfaceThread: vi.fn() }) }));
vi.mock("sonner", () => ({ toast: { error: vi.fn() } }));

function submit(threadId: string | null) {
  const { result } = renderHook(() =>
    useChatSubmit({
      threadId, workspaceReady: true, workspace: null, input: "跑这个", setInput: () => {},
      contentBlocks: [], setContentBlocks: () => {}, msFiles: [], setMsFiles: () => {},
      hiddenContext: null, setHiddenContext: () => {}, artifactContext: {},
      resolvedApprovalMode: "auto", hasUserSubmittedRef: { current: false },
    }),
  );
  result.current.handleSubmit({ preventDefault() {} } as React.FormEvent);
  const sent = stream.submit.mock.calls[0][0].messages as Array<{ type: string; additional_kwargs?: unknown }>;
  return sent[sent.length - 1];
}

beforeEach(() => {
  stream.messages = [];
  stream.submit.mockClear();
  publishHint("t-h", null);
});

describe("the human message names the graph this window shows", () => {
  it("carries {panel, tab_id, selection}", () => {
    publishHint("t-h", { panel: "bottom-up", tab_id: "B", selection: ["s1"] });
    expect(submit("t-h").additional_kwargs).toEqual({ window_hint: { panel: "bottom-up", tab_id: "B", selection: ["s1"] } });
  });
  it("carries nothing when this window shows no graph of the thread", () => {
    publishHint("t-other", { panel: "bottom-up", tab_id: "X", selection: [] });
    expect(submit("t-h")).not.toHaveProperty("additional_kwargs");
  });
});
