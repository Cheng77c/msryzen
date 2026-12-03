import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { DiagnosticsSection } from "./DiagnosticsSection";

const NOTICE = "包内已对用户名与路径做脱敏，分享前请自行检查";

function zipResponse(filename = "diagnostics-20261009T010203Z-abcd1234.zip") {
  return new Response(new Uint8Array([0x50, 0x4b]), {
    status: 200,
    headers: {
      "Content-Type": "application/zip",
      "Content-Disposition": `attachment; filename*=UTF-8''${filename}`,
      "X-Diag-Omitted": "0",
    },
  });
}

let saved: { name: string; href: string }[] = [];

beforeEach(() => {
  saved = [];
  vi.unstubAllGlobals();
  (URL as unknown as { createObjectURL: unknown }).createObjectURL = vi.fn(() => "blob:diag");
  (URL as unknown as { revokeObjectURL: unknown }).revokeObjectURL = vi.fn();
  vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function (this: HTMLAnchorElement) {
    saved.push({ name: this.download, href: this.href });
  });
});
afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("DiagnosticsSection", () => {
  it("POSTs with no body to the node's diagnostics route and saves the blob under the server's file name", async () => {
    const fetchMock = vi.fn(async () => zipResponse());
    vi.stubGlobal("fetch", fetchMock);
    render(<DiagnosticsSection nodeId="n 1" />);
    fireEvent.click(screen.getByTestId("diag-export"));

    await waitFor(() => expect(saved).toHaveLength(1));
    expect(saved[0].name).toBe("diagnostics-20261009T010203Z-abcd1234.zip");
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(String(url)).toMatch(/\/nodes\/n%201\/diagnostics$/);
    expect(init.method).toBe("POST");
    expect(init.body).toBeUndefined();
    expect(await screen.findByTestId("diag-notice")).toHaveTextContent(NOTICE);
    expect(screen.queryByTestId("diag-error")).toBeNull();
  });

  it.each([
    [413, "包体过大，已省略日志中段仍超出上限。"],
    [429, "此节点正在导出诊断包"],
    [404, "节点不存在"],
    [504, "诊断包收集超时，已中止导出，请稍后重试。"],
  ])("shows the server's own words for HTTP %i", async (status, detail) => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response(JSON.stringify({ detail }), {
        status,
        headers: { "Content-Type": "application/json" },
      })),
    );
    render(<DiagnosticsSection nodeId="n1" />);
    fireEvent.click(screen.getByTestId("diag-export"));

    expect(await screen.findByTestId("diag-error")).toHaveTextContent(detail);
    expect(saved).toHaveLength(0);
    expect(screen.queryByTestId("diag-notice")).toBeNull();
  });

  it("shows detail.message when the server answers with a coded detail", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response(JSON.stringify({ detail: { code: "THREAD_DELETING", message: "会话正在删除" } }), {
        status: 409,
      })),
    );
    render(<DiagnosticsSection nodeId="n1" />);
    fireEvent.click(screen.getByTestId("diag-export"));
    expect(await screen.findByTestId("diag-error")).toHaveTextContent("会话正在删除");
  });

  it("disables the button and shows progress while the export runs, then re-enables it", async () => {
    let release!: (r: Response) => void;
    const fetchMock = vi.fn(() => new Promise<Response>((res) => { release = res; }));
    vi.stubGlobal("fetch", fetchMock);
    render(<DiagnosticsSection nodeId="n1" />);
    const button = screen.getByTestId("diag-export");
    fireEvent.click(button);

    await waitFor(() => expect(button).toBeDisabled());
    expect(screen.getByTestId("diag-busy")).toBeInTheDocument();
    fireEvent.click(button);
    expect(fetchMock).toHaveBeenCalledTimes(1);

    release(zipResponse());
    await waitFor(() => expect(button).not.toBeDisabled());
    expect(screen.queryByTestId("diag-busy")).toBeNull();
  });

  it("does not offer the export without a node", () => {
    render(<DiagnosticsSection nodeId={null} />);
    expect(screen.getByTestId("diag-export")).toBeDisabled();
  });
});
