import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { ArtifactPanel } from "./ArtifactPanel";
import type { ArtifactDescriptor } from "./ArtifactCard";
import { num } from "./viewers/TableViewer";

const base: ArtifactDescriptor = {
  artifact_id: "artifact-1",
  version: 1,
  title: "Artifact",
  kind: "table",
  mime: "text/tab-separated-values",
  bytes: 20,
  sha256: "abc",
  url: "/artifacts/artifact-1?version=1",
};

afterEach(() => vi.unstubAllGlobals());

describe("ArtifactPanel", () => {
  it("keeps missing numeric values missing", async () => {
    expect(Number.isNaN(num(null))).toBe(true);
    expect(Number.isNaN(num(""))).toBe(true);
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        text: async () => "name\tvalue\nmissing\t\npresent\t2\n",
      }),
    );

    render(<ArtifactPanel artifact={base} />);

    await screen.findByText("missing");
    const missingRow = screen.getByText("missing").closest("tr");
    expect(missingRow).not.toHaveTextContent("0");
  });

  it("sorts table rows by a numeric column", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        text: async () => "name\tvalue\nlarge\t10\nsmall\t2\n",
      }),
    );
    render(<ArtifactPanel artifact={base} />);
    await screen.findByText("large");

    // 排序按钮的名字走词典（原来写死英文「Sort by value」）。
    fireEvent.click(screen.getByRole("button", { name: "按 value 排序" }));

    await waitFor(() => {
      const rows = screen.getAllByRole("row");
      expect(rows[1]).toHaveTextContent("small");
      expect(rows[2]).toHaveTextContent("large");
    });
  });

  it("JSON 代码产物显示成可折叠的树，而不是被 Markdown 挤成一段", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        text: async () => '{"counts": {"psm": 71448}, "steps": ["db", "search"]}',
        json: async () => ({ versions: [] }),
      }),
    );
    render(
      <ArtifactPanel
        artifact={{ ...base, kind: "code", mime: "application/json" }}
      />,
    );
    const tree = await screen.findByTestId("json-tree");
    expect(tree).toHaveTextContent("71448");
    // 第三层默认收起，只显示项数。
    const steps = screen.getByRole("button", { name: /steps/ });
    expect(steps).toHaveAttribute("aria-expanded", "true");
    fireEvent.click(steps);
    expect(steps).toHaveAttribute("aria-expanded", "false");
    expect(steps).toHaveTextContent("2 项");
  });

  it("图片：点图片在适应窗口与 100% 之间切换，按钮逐级缩放", () => {
    render(
      <ArtifactPanel
        artifact={{ ...base, kind: "image", mime: "image/png", title: "Volcano" }}
      />,
    );
    const img = screen.getByRole("img", { name: "Volcano" });
    expect(screen.getByText("适应窗口")).toBeInTheDocument();
    fireEvent.click(img);
    expect(screen.getByText("100%")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "放大" }));
    expect(screen.getByText("150%")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "适应窗口" }));
    expect(screen.getByText("适应窗口", { selector: "span" })).toBeInTheDocument();
    // 图片复制的是链接，按钮如实写明。
    expect(screen.getByRole("button", { name: "复制链接" })).toBeInTheDocument();
  });

  it("shows a download fallback for unknown kinds", () => {
    render(<ArtifactPanel artifact={{ ...base, kind: "future-kind" }} />);

    // 兜底文案走词典（原来写死英文「cannot display future-kind」）。
    expect(screen.getByText(/无法显示「future-kind」/)).toBeInTheDocument();
    expect(
      screen.getByRole("link", { name: "下载 Artifact" }),
    ).toHaveAttribute("href", `${window.location.origin}/api${base.url}`);
  });

  it("switches between historical versions", async () => {
    const current = {
      ...base,
      kind: "markdown",
      version: 2,
      url: "/artifacts/artifact-1?version=2&thread_id=thread-1",
    };
    const first = {
      ...current,
      version: 1,
      url: "/artifacts/artifact-1?version=1&thread_id=thread-1",
    };
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((input: string) => {
        if (input.includes("/versions?")) {
          return Promise.resolve({
            ok: true,
            json: async () => ({ versions: [first, current] }),
          });
        }
        return Promise.resolve({
          ok: true,
          text: async () =>
            input.includes("version=1") ? "Version one" : "Version two",
        });
      }),
    );
    render(<ArtifactPanel artifact={current} />);
    await screen.findByText("Version two");

    fireEvent.change(await screen.findByLabelText("产物版本"), {
      target: { value: "1" },
    });

    expect(await screen.findByText("Version one")).toBeInTheDocument();
  });

  // B15: 坞里的产物面板最宽也只有 959 px，一份普通宽表报告要 2399 px。宽内容
  // 要的是整个窗口，所以面板自己提供全屏，Esc 退出。
  it("全屏查看把面板铺满视口，Esc 退回坞里", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        text: async () => "name\tvalue\nsample\t1\n",
        json: async () => ({ versions: [base] }),
      }),
    );

    render(<ArtifactPanel artifact={base} />);
    const panel = await screen.findByTestId("artifact-panel");
    expect(panel).toHaveAttribute("data-fullscreen", "off");

    fireEvent.click(screen.getByRole("button", { name: "全屏查看" }));
    expect(panel).toHaveAttribute("data-fullscreen", "on");
    expect(panel.className).toContain("fixed");

    fireEvent.keyDown(window, { key: "Escape" });
    await waitFor(() =>
      expect(panel).toHaveAttribute("data-fullscreen", "off"),
    );
  });

  it("does not reload versions when an equivalent descriptor is rerendered", async () => {
    const fetchMock = vi.fn().mockImplementation((input: string) => {
      if (input.includes("/versions?")) {
        return Promise.resolve({
          ok: true,
          json: async () => ({ versions: [base] }),
        });
      }
      return Promise.resolve({
        ok: true,
        text: async () => "name\tvalue\nsample\t1\n",
      });
    });
    vi.stubGlobal("fetch", fetchMock);

    const { rerender } = render(<ArtifactPanel artifact={base} />);
    await screen.findByText("sample");

    await act(async () => {
      rerender(<ArtifactPanel artifact={{ ...base }} />);
      await new Promise((resolve) => setTimeout(resolve, 0));
    });

    const versionRequests = fetchMock.mock.calls.filter(([input]) =>
      String(input).includes("/versions?"),
    );
    expect(versionRequests).toHaveLength(1);
  });
});
