import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { DataTable } from "./DataTable";

const headers = ["peptide", "score", "note"];
const rows = Array.from({ length: 520 }, (_, i) => [
  `PEP${i}`,
  String(i % 7 === 0 ? "" : (520 - i) / 10),
  i % 2 ? "odd" : "even",
]);

const bodyRows = () =>
  screen.getByRole("table").querySelectorAll("tbody tr");

describe("DataTable", () => {
  // jsdom 渲染上千行很慢，这里用 520 行验证「先 500、再补其余」。
  it("行多的表分批显示：先 500 行，「再显示」补上其余", () => {
    render(<DataTable headers={headers} rows={rows} />);
    expect(bodyRows()).toHaveLength(500);
    expect(screen.getByText("共 520 行")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "再显示 20 行" }));
    expect(bodyRows()).toHaveLength(520);
    expect(screen.queryByRole("button", { name: /再显示/ })).toBeNull();
  }, 20000);

  it("整列为数字的列右对齐、等宽数字；文字列不受影响", () => {
    render(<DataTable headers={headers} rows={rows.slice(0, 5)} />);
    const [first] = Array.from(bodyRows());
    const cells = within(first as HTMLElement).getAllByRole("cell");
    expect(cells[1]).toHaveClass("text-right", "tabular-nums");
    expect(cells[0]).not.toHaveClass("text-right");
  });

  it("点表头排序（缺值始终在最后），表头标出排序方向", () => {
    render(
      <DataTable
        headers={headers}
        rows={[
          ["a", "10", ""],
          ["b", "", ""],
          ["c", "2", ""],
        ]}
      />,
    );
    const sortScore = screen.getByRole("button", { name: "按 score 排序" });
    fireEvent.click(sortScore);
    expect(Array.from(bodyRows()).map((r) => r.firstChild?.textContent)).toEqual(["c", "a", "b"]);
    expect(sortScore.closest("th")).toHaveAttribute("aria-sort", "ascending");
    fireEvent.click(sortScore);
    expect(Array.from(bodyRows()).map((r) => r.firstChild?.textContent)).toEqual(["a", "c", "b"]);
    expect(sortScore.closest("th")).toHaveAttribute("aria-sort", "descending");
  });

  it("筛选行：匹配任意单元格，并显示匹配数", async () => {
    render(<DataTable headers={headers} rows={rows.slice(0, 20)} />);
    fireEvent.change(screen.getByRole("searchbox", { name: "筛选行" }), {
      target: { value: "PEP1" },
    });
    // PEP1, PEP10..PEP19
    await waitFor(() => expect(bodyRows()).toHaveLength(11));
    expect(screen.getByText("匹配 11 / 20 行")).toBeInTheDocument();
  });
});
