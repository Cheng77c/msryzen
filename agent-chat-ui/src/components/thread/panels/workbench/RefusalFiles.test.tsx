import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { RefusalFiles } from "./RefusalFiles";

afterEach(cleanup);

const bad = [
  { path: "/data/s/empty.mzML", reason: "[INPUT_EMPTY] /data/s/empty.mzML 为空" },
  { path: "D:\\数据\\cut.mzML", reason: "[INPUT_TRUNCATED] D:\\数据\\cut.mzML 只有 1.5 GB / 2.0 GB" },
];
const ok = ["/data/s/a.mzML", "/data/s/b.mzML", "/data/s/db.fasta"];

describe("RefusalFiles (E6)", () => {
  it("lists the files that failed, with why in words, and the ones that passed", () => {
    render(<RefusalFiles bad={bad} ok={ok} resubmit onDismiss={() => {}} />);
    expect(screen.getByTestId("wb-refusal-files")).toHaveTextContent("以下输入文件未通过检查（2 个）");
    const first = screen.getByTestId("wb-refusal-bad-0");
    expect(first).toHaveTextContent("empty.mzML");
    expect(first).toHaveTextContent("输入文件为空");
    expect(first).toHaveAttribute("title", "/data/s/empty.mzML");
    // The Windows path shows its name, the full path stays in the tooltip.
    expect(screen.getByTestId("wb-refusal-bad-1")).toHaveTextContent("cut.mzML");
    expect(screen.getByTestId("wb-refusal-bad-1").textContent).not.toContain("D:\\");
    expect(screen.getByTestId("wb-refusal-ok")).toHaveTextContent("通过检查的文件（3 个）");
    expect(screen.getByTestId("wb-refusal-ok")).toHaveTextContent("db.fasta");
  });

  it("says the rest can be resubmitted only when the backend says so", () => {
    const { rerender } = render(<RefusalFiles bad={bad} ok={ok} resubmit onDismiss={() => {}} />);
    expect(screen.getByTestId("wb-refusal-files")).toHaveTextContent(
      "其余文件已通过检查，去掉上面列出的文件后可以重新提交。",
    );
    rerender(<RefusalFiles bad={bad} ok={ok} resubmit={false} onDismiss={() => {}} />);
    expect(screen.getByTestId("wb-refusal-files").textContent).not.toContain("可以重新提交");
    expect(screen.getByTestId("wb-refusal-files")).toHaveTextContent("请先处理上述问题后再运行。");
  });

  it("shows no list of passed files when there are none, and can be dismissed", () => {
    const onDismiss = vi.fn();
    render(<RefusalFiles bad={bad} ok={[]} resubmit={false} onDismiss={onDismiss} />);
    expect(screen.queryByTestId("wb-refusal-ok")).toBeNull();
    fireEvent.click(screen.getByTestId("wb-refusal-dismiss"));
    expect(onDismiss).toHaveBeenCalledTimes(1);
  });

  it("speaks English without Chinese", () => {
    // What the backend wrote in a reason is its own text; the strip's words are ours.
    const asciiBad = [{ path: "/data/s/empty.mzML", reason: "[INPUT_EMPTY] /data/s/empty.mzML is empty" }];
    render(<RefusalFiles bad={asciiBad} ok={ok} resubmit lang="en" onDismiss={() => {}} />);
    expect(screen.getByTestId("wb-refusal-files").textContent).not.toMatch(/[一-鿿]/);
    expect(screen.getByTestId("wb-refusal-files")).toHaveTextContent("failed the check");
  });
});
