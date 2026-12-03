import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { AggregatedRun } from "../lib/shards";
import { FailureSection } from "./FailureSection";

afterEach(cleanup);

const failed = (over: Partial<AggregatedRun> = {}): AggregatedRun => ({
  node_id: "n1", status: "FAILED", output_files: [], resolved_inputs: [],
  error_code: "TOOL_EXIT", error_message: "msfragger exited with code 1",
  shards: null, failures: [{ shard: null, node_id: "n1", error_code: "TOOL_EXIT", error_message: "msfragger exited with code 1" }],
  node_ids: ["n1"], ...over,
});

describe("FailureSection (UI-2 / W4)", () => {
  it("shows the failure reason and code of a failed run", () => {
    render(<FailureSection run={failed()} />);
    expect(screen.getByTestId("failure-section")).toHaveTextContent("msfragger exited with code 1");
    expect(screen.getByTestId("failure-section")).toHaveTextContent("TOOL_EXIT");
  });

  it.each([
    ["[PAIRING_AMBIGUOUS] cannot tell which sample these files belong to: a.mzML", "无法判定这些文件分别属于哪个样本"],
    ["[PAIRING_UNMATCHED] these files belong to no sample: b.mzML", "这些文件不属于任何一个样本"],
  ])("explains a sample pairing failure in writing above the tool's words (%s)", (message, words) => {
    render(<FailureSection run={failed({ error_code: null, error_message: message, failures: [{ shard: null, node_id: "n1", error_code: null, error_message: message }] })} />);
    expect(screen.getByTestId("failure-why-0")).toHaveTextContent(words);
    expect(screen.getByTestId("failure-body-0")).toHaveTextContent(message);
  });

  it("adds no explanation to a failure that is not about samples", () => {
    render(<FailureSection run={failed()} />);
    expect(screen.queryByTestId("failure-why-0")).toBeNull();
  });

  it("renders nothing for a run that did not fail", () => {
    render(<FailureSection run={failed({ status: "COMPLETED", failures: [] })} />);
    expect(screen.queryByTestId("failure-section")).toBeNull();
  });

  it("does not assume one line: a long tool message is folded and can be expanded", () => {
    const long = Array.from({ length: 40 }, (_, i) => `line ${i}: tool output`).join("\n");
    render(
      <FailureSection
        run={failed({ error_message: long, failures: [{ shard: null, node_id: "n1", error_code: null, error_message: long }] })}
      />,
    );
    const body = screen.getByTestId("failure-body-0");
    expect(body.getAttribute("data-collapsed")).toBe("true");
    fireEvent.click(screen.getByTestId("failure-toggle-0"));
    expect(screen.getByTestId("failure-body-0").getAttribute("data-collapsed")).toBe("false");
    expect(screen.getByTestId("failure-body-0")).toHaveTextContent("line 39: tool output");
  });

  it("copies the full text", async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.assign(navigator, { clipboard: { writeText } });
    render(<FailureSection run={failed()} />);
    fireEvent.click(screen.getByTestId("failure-copy-0"));
    expect(writeText).toHaveBeenCalledWith("msfragger exited with code 1");
  });

  it("lists each failed shard of a fanned-out step with its shard name", () => {
    render(
      <FailureSection
        run={failed({
          shards: { total: 3, done: 1, failed: 2, live: 0 },
          failures: [
            { shard: "a", node_id: "na", error_code: null, error_message: "bad a" },
            { shard: "b", node_id: "nb", error_code: null, error_message: "bad b" },
          ],
        })}
      />,
    );
    const sec = screen.getByTestId("failure-section");
    expect(sec).toHaveTextContent("分片 a");
    expect(sec).toHaveTextContent("bad b");
  });

  it("says so when the backend recorded no reason", () => {
    render(<FailureSection run={failed({ error_message: null, error_code: null, failures: [{ shard: null, node_id: "n1", error_code: null, error_message: null }] })} />);
    expect(screen.getByTestId("failure-section")).toHaveTextContent("没有记录失败原因");
  });
});
