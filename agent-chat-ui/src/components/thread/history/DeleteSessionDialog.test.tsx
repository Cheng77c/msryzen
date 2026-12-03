import type { Thread } from "@langchain/langgraph-sdk";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { LANG_STORAGE_KEY, LangProvider } from "@/i18n";
import { DeleteSessionDialog } from "./DeleteSessionDialog";

const PREVIEW = {
  thread_id: "t1",
  workflows: 1,
  runs: 2,
  nodes: 4,
  autosearch_runs: 0,
  dirs: [{ path: "/ws/.msryzen/runs/t1", bytes: 4096 }],
  total_bytes: 4096,
  shared_files: [],
  skipped_paths: [],
  blockers: [],
};

beforeEach(() => {
  window.localStorage.setItem(LANG_STORAGE_KEY, "zh");
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  window.localStorage.clear();
});

describe("DeleteSessionDialog D-169 文案与 confirmed:true 守卫", () => {
  it("展示 .msryzen/、客户目录不受影响、发版备份残留与在途作业先停，未经确认不发删除请求", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/deletion-preview")) {
        return new Response(JSON.stringify(PREVIEW), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      if (url.endsWith("/delete")) {
        return new Response(JSON.stringify({ status: "deleted", thread_id: "t1", refused: [] }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      throw new Error(`unexpected ${url} ${init?.method ?? "GET"}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    const onDone = vi.fn();
    const thread = { thread_id: "t1", values: { messages: [{ type: "human", content: "Sample run" }] } } as unknown as Thread;
    render(
      <LangProvider>
        <DeleteSessionDialog
          thread={thread}
          onClose={vi.fn()}
          onDone={onDone}
          onBackground={vi.fn()}
          onSubmitState={vi.fn()}
          onCloseAutoFocus={vi.fn()}
        />
      </LangProvider>,
    );

    const will = await screen.findByTestId("sd-will-delete");
    const keep = screen.getByTestId("sd-will-keep");
    expect(will).toHaveTextContent(".msryzen/");
    expect(will).toHaveTextContent("在途");
    expect(keep).toHaveTextContent("客户目录");
    expect(keep).toHaveTextContent("发版备份");
    expect(keep).toHaveTextContent("文件系统或磁盘层面的物理残留不在保证范围内");
    expect(fetchMock.mock.calls.filter((c) => String(c[0]).endsWith("/delete"))).toHaveLength(0);

    fireEvent.click(screen.getByTestId("sd-confirm"));
    await waitFor(() => expect(onDone).toHaveBeenCalledTimes(1));
    const del = fetchMock.mock.calls.find((c) => String(c[0]).endsWith("/delete"));
    expect(del?.[1]?.body).toBe('{"confirmed":true}');
  });
});
