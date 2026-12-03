import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { AdaptInViewer, OpenInViewer, VISUALIZE_TIMEOUT_MS } from "./OpenInViewer";

afterEach(() => vi.unstubAllGlobals());

const json = (b: unknown, status = 200) => new Response(JSON.stringify(b), { status });

describe("OpenInViewer", () => {
  it("opens the returned link", async () => {
    const opened = vi.fn();
    vi.stubGlobal("open", opened);
    vi.stubGlobal("fetch", vi.fn(async () => json({ url: "https://v.example/x" })));
    render(<OpenInViewer nodeId="n1" />);
    fireEvent.click(screen.getByTestId("open-in-viewer"));
    await waitFor(() => expect(opened).toHaveBeenCalledWith("https://v.example/x", "_blank", "noopener"));
  });

  it.each(["reason", "error", "detail"])("shows the backend's %s under a written sentence", async (field) => {
    vi.stubGlobal("fetch", vi.fn(async () => json({ [field]: "node not completed" }, 400)));
    render(<OpenInViewer nodeId="n1" />);
    fireEvent.click(screen.getByTestId("open-in-viewer"));
    await waitFor(() => expect(screen.getByTestId("open-in-viewer-reason")).toHaveTextContent("原因：node not completed"));
    expect(screen.getByTestId("open-in-viewer-note")).toHaveTextContent("无法打开可视化。");
    expect(screen.getByTestId("open-in-viewer-note")).not.toHaveTextContent("当前不可用");
  });

  it("gives up after its time limit and says so", async () => {
    vi.stubGlobal("fetch", vi.fn((_u: string, init?: RequestInit) => new Promise((_r, rej) => {
      init?.signal?.addEventListener("abort", () => rej(new DOMException("aborted", "AbortError")));
    })));
    render(<OpenInViewer nodeId="n1" timeoutMs={20} />);
    fireEvent.click(screen.getByTestId("open-in-viewer"));
    await waitFor(() => expect(screen.getByTestId("open-in-viewer-note")).toHaveTextContent("可视化准备超时"));
    expect(screen.getByTestId("open-in-viewer")).not.toBeDisabled();
  });

  it("a request is one at a time, and unmounting aborts it without touching state", async () => {
    let signal: AbortSignal | undefined;
    const fetchMock = vi.fn((_u: string, init?: RequestInit) => new Promise((_r, rej) => {
      signal = init?.signal ?? undefined;
      signal?.addEventListener("abort", () => rej(new DOMException("aborted", "AbortError")));
    }));
    vi.stubGlobal("fetch", fetchMock);
    const err = vi.spyOn(console, "error").mockImplementation(() => {});
    const { unmount } = render(<OpenInViewer nodeId="n1" />);
    fireEvent.click(screen.getByTestId("open-in-viewer"));
    fireEvent.click(screen.getByTestId("open-in-viewer"));
    expect(fetchMock).toHaveBeenCalledTimes(1);
    unmount();
    await act(async () => { await new Promise((r) => setTimeout(r, 10)); });
    expect(signal?.aborted).toBe(true);
    expect(err).not.toHaveBeenCalled();
    err.mockRestore();
  });

  it("a node change drops the request in flight", async () => {
    let signal: AbortSignal | undefined;
    vi.stubGlobal("fetch", vi.fn((_u: string, init?: RequestInit) => new Promise((_r, rej) => {
      signal = init?.signal ?? undefined;
      signal?.addEventListener("abort", () => rej(new DOMException("aborted", "AbortError")));
    })));
    const { rerender } = render(<OpenInViewer nodeId="n1" />);
    fireEvent.click(screen.getByTestId("open-in-viewer"));
    rerender(<OpenInViewer nodeId="n2" />);
    await waitFor(() => expect(signal?.aborted).toBe(true));
    expect(screen.getByTestId("open-in-viewer")).not.toBeDisabled();
    expect(screen.queryByTestId("open-in-viewer-note")).toBeNull();
  });

  it("uses a 300s default visualize timeout and offers inline adaptation when can_adapt is true", async () => {
    expect(VISUALIZE_TIMEOUT_MS).toBe(300_000);
    const opened = vi.fn();
    vi.stubGlobal("open", opened);
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        json({ viewable: false, can_adapt: true, reason: "暂无交互视图" }, 200),
      )
      .mockResolvedValueOnce(
        json({ ok: true, case_id: "c1", url: "https://v.example/agent-import-cases/c1" }, 201),
      );
    vi.stubGlobal("fetch", fetchMock);
    render(<OpenInViewer nodeId="n1" />);
    fireEvent.click(screen.getByTestId("open-in-viewer"));
    const adaptBtn = await screen.findByTestId("adapt-in-viewer");
    fireEvent.click(adaptBtn);
    await waitFor(() =>
      expect(opened).toHaveBeenCalledWith(
        "https://v.example/agent-import-cases/c1",
        "_blank",
        "noopener,noreferrer",
      ),
    );
  });
});

describe("AdaptInViewer", () => {
  it("creates an adaptation case and opens its workspace URL", async () => {
    const opened = vi.fn();
    vi.stubGlobal("open", opened);
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        json({ ok: true, case_id: "case-9", url: "https://v.example/agent-import-cases/case-9" }, 201),
      ),
    );
    render(<AdaptInViewer nodeId="n-adapt" />);
    fireEvent.click(screen.getByTestId("adapt-in-viewer"));
    await waitFor(() =>
      expect(opened).toHaveBeenCalledWith(
        "https://v.example/agent-import-cases/case-9",
        "_blank",
        "noopener,noreferrer",
      ),
    );
  });

  it("renders error note when adaptation fails", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => json({ error: "agent import disabled" }, 503)));
    render(<AdaptInViewer nodeId="n-adapt" />);
    fireEvent.click(screen.getByTestId("adapt-in-viewer"));
    await waitFor(() =>
      expect(screen.getByTestId("adapt-in-viewer-reason")).toHaveTextContent(
        "原因：agent import disabled",
      ),
    );
  });
});
