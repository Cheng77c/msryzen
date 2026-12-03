// Tests for the run-evidence summary and the missing_run / data_changed badges in Settings -> Memory.
import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";

import { MemoryReview } from "./MemoryReview";

const REF = {
  kind: "autosearch" as const,
  run_id: "as-run-7",
  tool: "toppic",
  metric_id: "proteoform_pass_count",
  metric_value: 1420,
  constraint: { fdr: 0.01, level: "proteoform" },
  input_fingerprint: "abcd1234abcd1234",
  captured_at: "2026-09-12T12:00:00.000000Z",
};

const base = {
  scope: "workspace" as const,
  created_at: "2026-09-12T12:00:00.000000Z",
  updated_at: "2026-09-12T12:00:00.000000Z",
  written_by: "user" as const,
  source_thread: null,
  source_thread_exists: false,
  size_bytes: 400,
  stale: false,
};

const OK = { ...base, name: "ok-run.md", description: "证据有效", evidence: [REF], evidence_status: "valid" };
const GONE = { ...base, name: "gone-run.md", description: "来源已删", evidence: [REF], evidence_status: "missing_run" };
const MOVED = { ...base, name: "moved-data.md", description: "数据变了", evidence: [REF], evidence_status: "data_changed" };
const PLAIN = { ...base, name: "plain.md", description: "无证据" };
const LIST = { memories: [OK, GONE, MOVED, PLAIN] };

function stubFetch(routes: Record<string, unknown>) {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL) => {
      const body = routes[String(input)];
      return { ok: body !== undefined, status: body !== undefined ? 200 : 404, json: async () => body ?? {} } as Response;
    }),
  );
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("设置 → 记忆：运行证据", () => {
  it("列表只给失效的条目挂 missing_run / data_changed 徽标", async () => {
    stubFetch({ "/api/memory?thread_id=t1": LIST });
    render(<MemoryReview threadId="t1" />);
    const gone = await screen.findByTestId("memory-row-workspace-gone-run.md");
    expect(within(gone).getByText("引用运行已删除")).toBeInTheDocument();
    const moved = screen.getByTestId("memory-row-workspace-moved-data.md");
    expect(within(moved).getByText("输入数据已变更")).toBeInTheDocument();
    for (const name of ["ok-run.md", "plain.md"]) {
      const row = screen.getByTestId(`memory-row-workspace-${name}`);
      expect(within(row).queryByText("引用运行已删除")).toBeNull();
      expect(within(row).queryByText("输入数据已变更")).toBeNull();
    }
  });

  it("详情展示关联证据摘要：运行、工具、指标与口径", async () => {
    stubFetch({
      "/api/memory?thread_id=t1": LIST,
      "/api/memory/workspace/ok-run.md?thread_id=t1": { ...OK, body: "正文" },
    });
    const user = userEvent.setup();
    render(<MemoryReview threadId="t1" />);
    await user.click(await screen.findByTestId("memory-open-workspace-ok-run.md"));
    const block = await screen.findByTestId("memory-evidence");
    expect(block).toHaveTextContent("as-run-7");
    expect(block).toHaveTextContent("toppic");
    expect(block).toHaveTextContent("proteoform_pass_count");
    expect(block).toHaveTextContent("1420");
    expect(block).toHaveTextContent("fdr=0.01");
    expect(screen.queryByTestId("memory-evidence-status")).toBeNull();
  });

  it("详情对失效证据显示状态标签与说明", async () => {
    stubFetch({
      "/api/memory?thread_id=t1": LIST,
      "/api/memory/workspace/gone-run.md?thread_id=t1": { ...GONE, body: "正文" },
      "/api/memory/workspace/moved-data.md?thread_id=t1": { ...MOVED, body: "正文" },
    });
    const user = userEvent.setup();
    render(<MemoryReview threadId="t1" />);
    await user.click(await screen.findByTestId("memory-open-workspace-gone-run.md"));
    expect(await screen.findByTestId("memory-evidence-status")).toHaveTextContent("引用运行已删除");
    await user.click(screen.getByTestId("memory-detail-back"));
    await user.click(await screen.findByTestId("memory-open-workspace-moved-data.md"));
    expect(await screen.findByTestId("memory-evidence-status")).toHaveTextContent("输入数据已变更");
  });

  it("没有证据的条目不显示证据区块", async () => {
    stubFetch({
      "/api/memory?thread_id=t1": LIST,
      "/api/memory/workspace/plain.md?thread_id=t1": { ...PLAIN, body: "正文" },
    });
    const user = userEvent.setup();
    render(<MemoryReview threadId="t1" />);
    await user.click(await screen.findByTestId("memory-open-workspace-plain.md"));
    await screen.findByTestId("memory-detail-body");
    expect(screen.queryByTestId("memory-evidence")).toBeNull();
  });
});
