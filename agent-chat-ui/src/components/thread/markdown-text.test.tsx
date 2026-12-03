// 宽内容各自横滚：聊天列本身绝不许出现横向滚动条（设计目标 3）。
// jsdom 没有排版引擎，量不出 scrollWidth，所以这里钉的是结构与类名契约；
// 真正的「量出来不溢出」由 scripts/e2e/workbench_e2e/layout_matrix.py 在浏览器里断言。
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import {
  CHAT_CONTENT_CLASS,
  CHAT_SCROLL_GRID_CLASS,
} from "./chat/ChatColumn";
import { FileOpenProvider, looksLikeFile } from "./chat/file-open-context";
import { MarkdownText } from "./markdown-text";

afterEach(cleanup);

describe("MarkdownText 的宽内容", () => {
  it("表格包在自己的横滚容器里，而不是把聊天列顶宽", () => {
    render(
      <MarkdownText>
        {"| a | b | c |\n|---|---|---|\n| 1 | 2 | 3 |\n"}
      </MarkdownText>,
    );
    const table = screen.getByRole("table");
    const wrapper = table.parentElement!;
    expect(wrapper.className).toContain("overflow-x-auto");
    expect(wrapper.className).toContain("max-w-full");
  });

  it("代码块自己横滚，且上限不再是一个固定的 max-w-4xl", () => {
    const { container } = render(
      <MarkdownText>{"```\nsome very long command line\n```"}</MarkdownText>,
    );
    const pre = container.querySelector("pre")!;
    expect(pre.className).toContain("overflow-x-auto");
    expect(pre.className).toContain("max-w-full");
    expect(pre.className).not.toContain("max-w-4xl");
  });

  it("正文允许在任意处断行，并且可以被收窄", () => {
    const { container } = render(<MarkdownText>{"文本"}</MarkdownText>);
    const root = container.querySelector(".markdown-content")!;
    expect(root.className).toContain("[overflow-wrap:anywhere]");
    expect(root.className).toContain("min-w-0");
  });
});

describe("聊天列的滚动容器", () => {
  it("列轨道钉成 minmax(0,1fr)——auto 轨道会被正文的 max-width 撑成 860px", () => {
    expect(CHAT_SCROLL_GRID_CLASS).toContain("grid-cols-[minmax(0,1fr)]");
  });

  it("正文上限用 rem（随界面缩放一起变）并且可以被收窄", () => {
    expect(CHAT_CONTENT_CLASS).toContain("max-w-[min(47.5rem,100%)]");
    expect(CHAT_CONTENT_CLASS).toContain("min-w-0");
    expect(CHAT_CONTENT_CLASS).not.toContain("max-w-[860px]");
  });
});

describe("表格样式（界面重构）", () => {
  const md = "| 蛋白 | 质量 | E 值 |\n|---|---|---|\n| ATP5F1B | 51 769.62 | 3.2e-47 |\n| VDAC1 | 30 754.45 | 1.8e-39 |\n";

  it("有圆角边框、浅灰表头；整列都是数字的列（含表头）右对齐并用等宽数字", () => {
    render(<MarkdownText>{md}</MarkdownText>);
    const table = screen.getByRole("table");
    expect(table.parentElement!.className).toContain("rounded-[14px]");
    const heads = screen.getAllByRole("columnheader");
    expect(heads[0].className).toContain("bg-surface-2");
    expect(heads[0].classList.contains("text-right")).toBe(false);
    expect(heads[1].classList.contains("text-right")).toBe(true);
    expect(heads[2].classList.contains("text-right")).toBe(true);
    const cells = screen.getAllByRole("cell");
    expect(cells[0].classList.contains("text-right")).toBe(false); // 文本列
    expect(cells[1].classList.contains("text-right")).toBe(true);
    expect(cells[1].classList.contains("tabular-nums")).toBe(true);
    expect(cells[1].classList.contains("font-mono")).toBe(true);
  });

  it("含非数字内容的列不右对齐", () => {
    render(<MarkdownText>{"| a | b |\n|---|---|\n| 1 | x |\n| 2 | 3 |\n"}</MarkdownText>);
    const cells = screen.getAllByRole("cell");
    expect(cells[0].classList.contains("text-right")).toBe(true);
    expect(cells[1].classList.contains("text-right")).toBe(false);
  });
});

describe("文件引用 chip", () => {
  it("行内代码是文件名时画成 chip；不是文件的代码保持原样", () => {
    const { container } = render(
      <MarkdownText>{"结果保存为 `Mit_Old1_T1.tsv`，调用 `os.path` 和 `x = 1`。"}</MarkdownText>,
    );
    expect(screen.getByText("Mit_Old1_T1.tsv").closest("span.inline-flex")!.className).toContain("bg-muted");
    expect(container.querySelectorAll("code")).toHaveLength(2);
  });

  it("在聊天列里可点击：交给上下文的打开函数，参数是原文件名", () => {
    const open = vi.fn();
    render(
      <FileOpenProvider value={open}>
        <MarkdownText>{"见 `data/report.pdf`"}</MarkdownText>
      </FileOpenProvider>,
    );
    // chip 上只显示文件名，完整路径在悬停提示里
    fireEvent.click(screen.getByRole("button", { name: "report.pdf" }));
    expect(screen.getByTitle("data/report.pdf")).toBeInTheDocument();
    expect(open).toHaveBeenCalledWith("data/report.pdf");
  });

  it("looksLikeFile：只认数据 / 结果 / 文档类扩展名，不把代码片段当文件", () => {
    for (const ok of ["a.tsv", "dir/sub/b.mzML", "C:\\Users\\me\\c.raw", "Mit_Old1_T1_ms2.msalign"]) {
      expect(looksLikeFile(ok), ok).toBe(true);
    }
    for (const no of ["os.path", "v1.2", "foo(bar).py", "a b c.tsv x", "x = 1", "README"]) {
      expect(looksLikeFile(no), no).toBe(false);
    }
  });
});

describe("MarkdownText 的产物链接", () => {
  it("回复里按后端路径写的产物链接指向 API，而不是前端自身（原先 404）", () => {
    const prev = process.env.NEXT_PUBLIC_API_URL;
    process.env.NEXT_PUBLIC_API_URL = "http://backend:50004";
    try {
      render(
        <MarkdownText>
          {"[报告]( /artifacts/abc?version=1&thread_id=t ) 和 [外链](https://example.org/x)"}
        </MarkdownText>,
      );
      expect(screen.getByText("报告").getAttribute("href")).toBe(
        "http://backend:50004/artifacts/abc?version=1&thread_id=t",
      );
      expect(screen.getByText("外链").getAttribute("href")).toBe("https://example.org/x");
    } finally {
      process.env.NEXT_PUBLIC_API_URL = prev;
    }
  });
});
