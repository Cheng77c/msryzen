import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { FileChip } from "./FileChip";
import { FileOpenProvider, splitFileRefs } from "./file-open-context";

afterEach(cleanup);

describe("FileChip", () => {
  it("只显示文件名，完整路径放在悬停提示里；可点击时交出完整路径", () => {
    const open = vi.fn();
    const path = "/ws/demo/results/psm.tsv";
    render(
      <FileOpenProvider value={open}>
        <FileChip path={path} />
      </FileOpenProvider>,
    );
    expect(screen.getByText("psm.tsv")).toBeInTheDocument();
    expect(screen.queryByText(path)).toBeNull();
    fireEvent.click(screen.getByTitle(path));
    expect(open).toHaveBeenCalledWith(path);
  });

  it("待发送的引用带移除按钮", () => {
    const onRemove = vi.fn();
    render(<FileChip path="/ws/a.csv" onRemove={onRemove} />);
    fireEvent.click(screen.getByRole("button", { name: "移除" }));
    expect(onRemove).toHaveBeenCalledOnce();
  });
});

describe("splitFileRefs", () => {
  it("把消息里的绝对文件路径切出来，其余文字原样保留", () => {
    expect(splitFileRefs("看下 /ws/demo/results/psm.tsv 的 FDR")).toEqual([
      { kind: "text", text: "看下 " },
      { kind: "file", path: "/ws/demo/results/psm.tsv" },
      { kind: "text", text: " 的 FDR" },
    ]);
  });

  it("Windows 路径也认；相对路径、网址、没有扩展名的不当文件", () => {
    expect(splitFileRefs("C:\\data\\a.mzML 和 b.tsv")).toEqual([
      { kind: "file", path: "C:\\data\\a.mzML" },
      { kind: "text", text: " 和 b.tsv" },
    ]);
    expect(splitFileRefs("见 https://x.org/a.tsv 与 /usr/bin")).toEqual([
      { kind: "text", text: "见 https://x.org/a.tsv 与 /usr/bin" },
    ]);
  });
});
