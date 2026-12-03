import { createElement } from "react";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { OutputPreview } from "./inspectorTabs";

const TOTAL = 250; // data rows of the pretend table
const PAGE = 99; // data rows per page (100 lines including the header)

/** What the backend answers for `offset`, as the real endpoint pages a table. */
function answer(path: string, offset: number, extra: Record<string, unknown> = {}) {
  const n = Math.max(0, Math.min(PAGE, TOTAL - offset));
  const rows = Array.from({ length: n }, (_, i) => `row${offset + i + 1}`);
  const end = offset + n;
  return {
    ok: true, path, size_bytes: 1234, preview: ["h1\th2", ...rows].join("\n"),
    truncated_bytes: false, lines_returned: n + 1, offset,
    next_offset: end < TOTAL ? end : null, rows_total: TOTAL, rows_total_complete: true,
    header_row: "h1\th2", ...extra,
  };
}

const offsetOf = (url: string) => Number(new URL(url, "http://x").searchParams.get("offset") ?? 0);
const pathOf = (url: string) => new URL(url, "http://x").searchParams.get("path") ?? "";
const requested: string[] = [];

function stub(handler: (url: string) => Response | Promise<Response>) {
  requested.length = 0;
  vi.stubGlobal("fetch", vi.fn(async (u: string) => {
    requested.push(u);
    return handler(u);
  }));
}
const json = (b: unknown) => new Response(JSON.stringify(b));

afterEach(() => vi.unstubAllGlobals());

const mount = (files = ["/o/big.tsv"]) =>
  render(createElement(OutputPreview, { nodeId: "n1", outputFiles: files }));

describe("OutputPreview paging", () => {
  it("walks three pages forward and one back, keeping the header on each", async () => {
    stub((u) => json(answer(pathOf(u), offsetOf(u))));
    mount();

    await waitFor(() => expect(screen.getByTestId("bu-output-pre")).toHaveTextContent("row1"));
    expect(screen.getByTestId("bu-output-range")).toHaveTextContent("第 1–99 行，共 250 行");
    expect(screen.getByTestId("bu-output-prev")).toBeDisabled();

    fireEvent.click(screen.getByTestId("bu-output-next"));
    await waitFor(() => expect(screen.getByTestId("bu-output-range")).toHaveTextContent("第 100–198 行"));
    expect(screen.getByTestId("bu-output-pre")).toHaveTextContent("h1");
    expect(screen.getByTestId("bu-output-pre")).toHaveTextContent("row100");

    fireEvent.click(screen.getByTestId("bu-output-next"));
    await waitFor(() => expect(screen.getByTestId("bu-output-range")).toHaveTextContent("第 199–250 行，共 250 行"));
    expect(screen.getByTestId("bu-output-next")).toBeDisabled();

    fireEvent.click(screen.getByTestId("bu-output-prev"));
    await waitFor(() => expect(screen.getByTestId("bu-output-range")).toHaveTextContent("第 100–198 行"));
    expect(requested.map(offsetOf)).toEqual([0, 99, 198, 99]);
  });

  it("a next_offset that does not advance stops the paging", async () => {
    stub((u) => json(answer(pathOf(u), offsetOf(u), { offset: offsetOf(u), next_offset: offsetOf(u) })));
    mount();
    await waitFor(() => expect(screen.getByTestId("bu-output-pre")).toBeInTheDocument());
    expect(screen.queryByTestId("bu-output-pager")).toBeNull(); // no way to ask again
    expect(requested).toHaveLength(1);
  });

  it("the truncation banner means this page was cut, not that the file is large", async () => {
    stub((u) => {
      const off = offsetOf(u);
      return json(answer(pathOf(u), off, off === 0 ? { truncated_bytes: true, next_offset: 40 } : {}));
    });
    mount();
    await waitFor(() => expect(screen.getByTestId("bu-output-truncated")).toBeInTheDocument());
    expect(screen.getByTestId("bu-output-truncated")).toHaveTextContent("本页超过 256 KB 上限");
    // The next page is a whole page: no banner, though the file is the same big file.
    fireEvent.click(screen.getByTestId("bu-output-next"));
    await waitFor(() => expect(screen.getByTestId("bu-output-range")).toHaveTextContent("第 41–"));
    expect(screen.queryByTestId("bu-output-truncated")).toBeNull();
  });

  it("an uncounted total is said so, and a short file shows no pager", async () => {
    stub((u) => json(answer(pathOf(u), offsetOf(u), { rows_total: null, rows_total_complete: false })));
    mount();
    await waitFor(() => expect(screen.getByTestId("bu-output-range")).toHaveTextContent("总行数未统计"));

    stub((u) => json({ ...answer(pathOf(u), 0), next_offset: null, lines_returned: 3, preview: "h\na\nb", rows_total: 2 }));
    cleanup();
    mount(["/o/small.tsv"]);
    await waitFor(() => expect(screen.getByTestId("bu-output-pre")).toHaveTextContent("a"));
    expect(screen.queryByTestId("bu-output-pager")).toBeNull();
  });

  it("an answer that arrives after the file was switched is dropped", async () => {
    let releaseSlow: (r: Response) => void = () => {};
    stub((u) =>
      pathOf(u) === "/o/slow.tsv"
        ? new Promise<Response>((res) => { releaseSlow = res; })
        : json({ ...answer("/o/fast.tsv", 0), preview: "FAST" }));
    mount(["/o/slow.tsv", "/o/fast.tsv"]);

    await waitFor(() => expect(requested).toHaveLength(1));
    fireEvent.change(screen.getByTestId("bu-output-select"), { target: { value: "/o/fast.tsv" } });
    await waitFor(() => expect(screen.getByTestId("bu-output-pre")).toHaveTextContent("FAST"));

    await act(async () => { releaseSlow(json({ ...answer("/o/slow.tsv", 0), preview: "SLOW" })); });
    expect(screen.getByTestId("bu-output-pre")).toHaveTextContent("FAST");
    expect(screen.getByTestId("bu-output-pre")).not.toHaveTextContent("SLOW");
  });

  it("switching files starts again from the first page", async () => {
    stub((u) => json({ ...answer(pathOf(u), offsetOf(u)), path: pathOf(u) }));
    mount(["/o/a.tsv", "/o/b.tsv"]);
    await waitFor(() => expect(screen.getByTestId("bu-output-range")).toHaveTextContent("第 1–99"));
    fireEvent.click(screen.getByTestId("bu-output-next"));
    await waitFor(() => expect(screen.getByTestId("bu-output-range")).toHaveTextContent("第 100–"));
    fireEvent.change(screen.getByTestId("bu-output-select"), { target: { value: "/o/b.tsv" } });
    await waitFor(() => expect(screen.getByTestId("bu-output-range")).toHaveTextContent("第 1–99"));
    expect(requested.map((u) => [pathOf(u), offsetOf(u)])).toEqual([
      ["/o/a.tsv", 0], ["/o/a.tsv", 99], ["/o/b.tsv", 0],
    ]);
  });
});

describe("OutputPreview failures", () => {
  it("retry re-sends the CURRENT page, not the first one", async () => {
    let failOnce = true;
    stub((u) => {
      if (offsetOf(u) === 99 && failOnce) { failOnce = false; return new Response("x", { status: 502 }); }
      return json(answer(pathOf(u), offsetOf(u)));
    });
    mount();
    await waitFor(() => expect(screen.getByTestId("bu-output-range")).toHaveTextContent("第 1–99"));
    fireEvent.click(screen.getByTestId("bu-output-next"));
    await waitFor(() => expect(screen.getByTestId("bu-output-retry")).toBeInTheDocument());
    fireEvent.click(screen.getByTestId("bu-output-retry"));
    await waitFor(() => expect(screen.getByTestId("bu-output-range")).toHaveTextContent("第 100–198"));
    expect(requested.map(offsetOf)).toEqual([0, 99, 99]);
  });

  it("each cause gets its own written sentence; the backend's reason is a note", async () => {
    stub(() => { throw new TypeError("Failed to fetch"); });
    mount();
    await waitFor(() => expect(screen.getByTestId("bu-output-error")).toHaveTextContent("网络连接中断"));
    expect(screen.getByTestId("bu-output-error")).not.toHaveTextContent("超时");
    cleanup();

    stub(() => new Response("<html/>"));
    mount();
    await waitFor(() => expect(screen.getByTestId("bu-output-error")).toHaveTextContent("格式有误"));
    cleanup();

    stub(() => new Response(JSON.stringify({ ok: false, error: "file does not exist on disk" }), { status: 404 }));
    mount();
    await waitFor(() => expect(screen.getByTestId("bu-output-error")).toHaveTextContent("后端拒绝了本次读取（HTTP 404）"));
    expect(screen.getByTestId("bu-output-error-reason")).toHaveTextContent("原因：file does not exist on disk");
    expect(screen.getByTestId("bu-output-error").textContent).not.toContain("Error:");
  });

  it("the labels follow the interface language", () => {
    render(createElement(OutputPreview, { nodeId: null, outputFiles: [] }));
    expect(screen.getByText("运行完成后可预览产物。")).toBeInTheDocument();
    cleanup();
    render(createElement(OutputPreview, { nodeId: "n1", outputFiles: [] }));
    expect(screen.getByText("暂无产物文件。")).toBeInTheDocument();
    cleanup();
    stub((u) => json(answer(pathOf(u), 0)));
    mount();
    expect(screen.getByText("文件")).toBeInTheDocument();
    expect(screen.getByText("正在读取…")).toBeInTheDocument();
  });
});
