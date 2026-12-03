import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { NodeCard, type NodeCardData } from "./NodeCard";
import { BACKEND_RUN_STATUSES } from "../lib/runStatus";

afterEach(cleanup);

const data = (extra: Partial<NodeCardData> = {}): NodeCardData => ({
  step_id: "B", family: "rescoring", tool: "msbooster", paramsCount: 1,
  dimmed: false, selected: false, dataMissing: false, runStatus: null,
  ...extra,
});
const color = { bg: "#eef0f3", border: "#6a737e" };

describe("NodeCard failure and shard display", () => {
  it("shows why a failed step failed (first line, full text in the tooltip)", () => {
    render(
      <NodeCard
        data={data({ runStatus: "FAILED", runError: "tool exited 1\nstack line 2" })}
        familyColor={color}
      />,
    );
    const el = screen.getByTestId("bu-node-error-B");
    expect(el).toHaveTextContent("tool exited 1");
    expect(el.getAttribute("title")).toContain("stack line 2");
  });

  it("shows no reason line for a step that did not fail", () => {
    render(<NodeCard data={data({ runStatus: "COMPLETED", runError: null })} familyColor={color} />);
    expect(screen.queryByTestId("bu-node-error-B")).toBeNull();
  });

  it("aggregates a fanned-out step: 失败 · 2/3", () => {
    render(
      <NodeCard
        data={data({ runStatus: "FAILED", runShards: { total: 3, done: 2, failed: 1, live: 0 } })}
        familyColor={color}
      />,
    );
    expect(screen.getByTestId("bu-node-status-B")).toHaveTextContent("失败 · 2/3");
  });

  it("P5-N2 C3: a step the back end counts shows failed over total", () => {
    render(
      <NodeCard
        data={data({ runStatus: "FAILED", runShards: { total: 3, done: 2, failed: 1, live: 0, backend: true } })}
        familyColor={color}
      />,
    );
    expect(screen.getByTestId("bu-node-status-B")).toHaveTextContent("失败 · 1/3");
  });

  it("P5-N2 C5: a partly done fan-out reads 部分完成 with its progress", () => {
    render(
      <NodeCard
        data={data({ runStatus: "PARTIAL", runShards: { total: 2, done: 1, failed: 0, live: 0, backend: true } })}
        familyColor={color}
      />,
    );
    expect(screen.getByTestId("bu-node-status-B")).toHaveTextContent("部分完成 · 1/2");
  });

  it("tells a submit failure from a run failure", () => {
    render(<NodeCard data={data({ runStatus: "SUBMIT_FAILED" })} familyColor={color} />);
    expect(screen.getByTestId("bu-node-status-B")).toHaveTextContent("提交失败");
  });

  it("every backend status has a Chinese pill", () => {
    for (const status of BACKEND_RUN_STATUSES) {
      const { unmount } = render(<NodeCard data={data({ runStatus: status })} familyColor={color} />);
      expect(screen.getByTestId("bu-node-status-B").textContent, status).toMatch(/[一-鿿]/);
      unmount();
    }
  });
});
