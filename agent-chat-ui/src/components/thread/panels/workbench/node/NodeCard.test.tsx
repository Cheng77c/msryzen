import { cleanup, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { NodeCard, type NodeCardData } from "./NodeCard";

const data = (extra: Partial<NodeCardData> = {}): NodeCardData => ({
  step_id: "B", family: "rescoring", tool: "msbooster", paramsCount: 1,
  dimmed: false, selected: false, dataMissing: false, runStatus: null,
  ...extra,
});
const color = { bg: "#eef0f3", border: "#6a737e" };

describe("NodeCard", () => {
  it("says a tool was disabled in settings", () => {
    render(<NodeCard data={data({ disabled: true })} familyColor={color} />);
    expect(screen.getByTestId("bu-node-disabled-B")).toHaveTextContent("已在设置中停用");
  });

  it("says nothing of the sort for an enabled tool", () => {
    render(<NodeCard data={data()} familyColor={color} />);
    expect(screen.queryByTestId("bu-node-disabled-B")).toBeNull();
  });

  it("names the dataset a step still needs", () => {
    render(
      <NodeCard data={data({ dataMissing: true, needInputs: "序列库 FASTA" })} familyColor={color} />,
    );
    expect(screen.getByTestId("wb-card-need-B")).toHaveTextContent("待选：序列库 FASTA");
  });

  it("shows the chosen file by name, and how many more there are", () => {
    render(
      <NodeCard data={data({ inputFile: "/data/run1.raw", inputFileCount: 3 })} familyColor={color} />,
    );
    expect(screen.getByTestId("wb-card-file-B")).toHaveTextContent("run1.raw");
    expect(screen.getByTestId("wb-card-inputs-B")).toHaveTextContent("+2");
  });

  it("says a step with nothing to choose takes its input from upstream", () => {
    render(<NodeCard data={data({ upstreamOnly: true })} familyColor={color} />);
    expect(screen.getByTestId("wb-card-inputs-B")).toHaveTextContent("上游输入");
  });

  it("keeps `bu-node-*` to the card itself, so a prefix match counts one per step", () => {
    // The browser suite counts steps with [data-testid^="bu-node-"]; the input
    // summary once doubled that count and the layout helper gave up silently.
    for (const extra of [
      { dataMissing: true, needInputs: "序列库 FASTA" },
      { inputFile: "/data/run1.raw", inputFileCount: 1 },
      { upstreamOnly: true },
    ]) {
      const { container, unmount } = render(<NodeCard data={data(extra)} familyColor={color} />);
      expect(container.querySelectorAll('[data-testid^="bu-node-"]')).toHaveLength(1);
      unmount();
    }
  });

  it("flashes when asked to", () => {
    render(<NodeCard data={data({ flash: true })} familyColor={color} />);
    expect(screen.getByTestId("bu-node-B")).toHaveClass("bu-node--flash");
  });

  it("speaks the language it is handed, outside any language provider", () => {
    // On the canvas X6 mounts the card in a React root of its own, where the
    // context default (Chinese) is all there is; the canvas passes the UI
    // language in the card's data.
    render(
      <NodeCard
        data={data({ lang: "en", dataMissing: true, needInputs: "Sequence database (FASTA)" })}
        familyColor={color}
      />,
    );
    expect(screen.getByTestId("wb-card-need-B")).toHaveTextContent(
      "To choose: Sequence database (FASTA)",
    );
    expect(screen.getByTestId("bu-node-B").textContent).not.toMatch(/[一-鿿]/);
  });

  it("counts the parameters in the reader's language, in words", () => {
    render(<NodeCard data={data({ paramsCount: 3 })} familyColor={color} />);
    expect(screen.getByTestId("bu-node-B")).toHaveTextContent("3 个参数");
    cleanup();
    render(<NodeCard data={data({ paramsCount: 1, lang: "en" })} familyColor={color} />);
    expect(screen.getByTestId("bu-node-B")).toHaveTextContent("1 param");
    expect(screen.getByTestId("bu-node-B")).not.toHaveTextContent("1 params");
  });

  it("E1: a step waiting for room on the host says so, in its own words and the queued look", () => {
    render(<NodeCard data={data({ runStatus: "PENDING_RESOURCE" })} familyColor={color} />);
    expect(screen.getByTestId("bu-node-status-B")).toHaveTextContent("等待资源");
    expect(screen.getByTestId("bu-node-B")).toHaveClass("bu-node--queued");
    cleanup();
    render(<NodeCard data={data({ runStatus: "PENDING" })} familyColor={color} />);
    expect(screen.getByTestId("bu-node-status-B")).toHaveTextContent("排队中");
    cleanup();
    render(<NodeCard data={data({ runStatus: "PENDING_RESOURCE", lang: "en" })} familyColor={color} />);
    expect(screen.getByTestId("bu-node-status-B")).toHaveTextContent("Waiting for resources");
  });

  it("renders INTERRUPTED status with interrupted styling and label", () => {
    render(<NodeCard data={data({ runStatus: "INTERRUPTED" })} familyColor={color} />);
    const el = screen.getByTestId("bu-node-status-B");
    expect(el).toHaveTextContent("已中断");
    expect(el.firstElementChild).toHaveClass("bu-node__status--interrupted");
  });
});
