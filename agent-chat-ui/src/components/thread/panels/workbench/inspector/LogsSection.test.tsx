import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { isErrorLine } from "../../bottom-up/plugins/inspectorTabs";
import { LogsSection } from "./LogsSection";

function stubLog(lines: string[]) {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("/api/nodes")) {
        return { ok: true, json: async () => ({ nodes: [{ output_dir: "/out/n1", status: "FAILED" }] }) } as Response;
      }
      return { ok: true, json: async () => ({ lines, offset: 99, done: true, status: "FAILED" }) } as Response;
    }),
  );
}

beforeEach(() => vi.unstubAllGlobals());
afterEach(() => cleanup());

describe("LogsSection", () => {
  it("marks the lines that report a failure and offers to go to the first", async () => {
    stubLog([
      "PTMProphet 3.0",
      "\u001b[31mERROR: java.lang.OutOfMemoryError: Java heap space\u001b[0m",
      "exit status 1",
    ]);
    render(<LogsSection nodeId="n1" tool="ptmprophet" />);

    const pre = await screen.findByTestId("log-pre");
    await waitFor(() => expect(pre).toHaveTextContent("Java heap space"));
    // Colour codes are stripped, not shown as text.
    expect(pre.textContent).not.toContain("[31m");
    const errs = pre.querySelectorAll(".nd-log__line--err");
    expect([...errs].map((e) => e.textContent?.trim())).toEqual([
      "ERROR: java.lang.OutOfMemoryError: Java heap space",
      "exit status 1",
    ]);
    expect(screen.getByTestId("log-jump-error")).toHaveTextContent("2 处错误");
    expect(screen.getByText("3 行")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("log-jump-error"));
    // Jumping stops following the end of the log.
    expect(screen.getByTestId("log-follow")).not.toBeChecked();
  });

  it("does not take a count of zero errors for an error", () => {
    expect(isErrorLine("Completed with 0 errors")).toBe(false);
    expect(isErrorLine("INFO[14:02:13] Done")).toBe(false);
    expect(isErrorLine("Traceback (most recent call last):")).toBe(true);
  });

  it("shows only the tail of a long log, the rest on request", async () => {
    stubLog(Array.from({ length: 620 }, (_, i) => `line ${i}`));
    render(<LogsSection nodeId="n1" tool="x" />);

    const pre = await screen.findByTestId("log-pre");
    await waitFor(() => expect(pre).toHaveTextContent("line 619"));
    expect(pre).not.toHaveTextContent("line 119 ");
    expect(pre.querySelectorAll(".nd-log__line")).toHaveLength(500);
    fireEvent.click(screen.getByRole("button", { name: "显示全部" }));
    expect(pre.querySelectorAll(".nd-log__line")).toHaveLength(620);
  });

  it("says there is nothing yet for a step that has never run", () => {
    render(<LogsSection nodeId={null} tool="x" />);
    expect(screen.getByTestId("logs-empty")).toBeInTheDocument();
  });
});
