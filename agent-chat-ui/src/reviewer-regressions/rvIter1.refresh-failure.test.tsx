import { act, renderHook, waitFor } from "@testing-library/react";
import { Client } from "@langchain/langgraph-sdk";
import { useStream } from "@langchain/langgraph-sdk/react";
import { expect, it, vi } from "vitest";
import { useServerHistory } from "@/hooks/useServerHistory";

it("一次正常运行后的历史刷新失败，不应清空已加载 checkpoint 和编辑元数据", async () => {
  const c = new Client({ apiUrl: "http://127.0.0.1:1" });
  const message = { id: "h1", type: "human", content: "request" };
  const saved = {
    values: { messages: [message] },
    next: [],
    tasks: [],
    checkpoint: { thread_id: "t", checkpoint_ns: "", checkpoint_id: "c1" },
    parent_checkpoint: {
      thread_id: "t",
      checkpoint_ns: "",
      checkpoint_id: "parent",
    },
    metadata: {},
    created_at: "2026-11-11T00:00:00Z",
  };
  vi.spyOn(c.threads, "getHistory")
    .mockResolvedValueOnce([saved] as any)
    .mockRejectedValueOnce(new Error("temporary error"));
  vi.spyOn(c.runs, "stream").mockImplementation(
    (() =>
      (async function* () {
        yield { event: "values", data: saved.values };
      })() as any) as any,
  );
  vi.spyOn(console, "error").mockImplementation(() => {});
  const h = renderHook(() => {
    const history = useServerHistory<any>(c, "t", 10);
    return useStream<any>({
      client: c,
      assistantId: "agent",
      threadId: "t",
      fetchStateHistory: { limit: 10 },
      thread: history,
    });
  });
  await waitFor(() => expect(h.result.current.history.length).toBe(1));
  expect(
    h.result.current.getMessagesMetadata(message as any)?.firstSeenState
      ?.parent_checkpoint?.checkpoint_id,
  ).toBe("parent");
  await act(async () => {
    await h.result.current.submit({}, { streamMode: ["values"] });
  });
  await waitFor(() => expect(h.result.current.isLoading).toBe(false));
  expect(h.result.current.messages.map((m: any) => m.id)).toEqual(["h1"]);
  expect(h.result.current.history.length).toBe(1);
  expect(
    h.result.current.getMessagesMetadata(message as any)?.firstSeenState
      ?.parent_checkpoint?.checkpoint_id,
  ).toBe("parent");
});
