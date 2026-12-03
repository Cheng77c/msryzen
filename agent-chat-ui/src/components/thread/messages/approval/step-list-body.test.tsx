import { afterEach, describe, expect, it } from "vitest";
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";

import { LangProvider } from "@/i18n";
import { RunnerInfo } from "@/lib/params-review-interrupt";
import { StepListBody } from "./step-list-body";

afterEach(() => {
  cleanup();
  window.localStorage.clear();
});

describe("StepListBody (desk-S2B2, design §5.1)", () => {
  it("describes a default-only step accurately in both languages", () => {
    const info: RunnerInfo = { steps: [{ id: "s", tool: "msconvert", display_params: {} }] };
    const { unmount } = render(<LangProvider><StepListBody info={info} /></LangProvider>);
    expect(screen.getByText("全部使用默认值")).toBeTruthy();
    expect(screen.queryByText("0 个参数")).toBeNull();
    fireEvent.click(screen.getByRole("button"));
    expect(screen.getByText("未调整参数，全部使用默认值")).toBeTruthy();
    unmount();

    window.localStorage.setItem("td.lang", "en");
    render(<LangProvider><StepListBody info={info} /></LangProvider>);
    expect(screen.getByText("All defaults")).toBeTruthy();
    expect(screen.queryByText("0 parameters")).toBeNull();
    fireEvent.click(screen.getByRole("button"));
    expect(screen.getByText("No parameters adjusted; all defaults used")).toBeTruthy();
  });

  it("counts adjusted parameters while retaining their values", () => {
    const info: RunnerInfo = { steps: [{ id: "s", tool: "msconvert",
      display_params: { threshold: 0.5, enabled: true } }] };
    const { unmount } = render(<LangProvider><StepListBody info={info} /></LangProvider>);
    expect(screen.getByText("已调整 2 个参数")).toBeTruthy();
    fireEvent.click(screen.getByRole("button"));
    expect(screen.getByText("threshold").parentElement?.textContent).toBe("threshold=0.5");
    expect(screen.getByText("enabled").parentElement?.textContent).toBe("enabled=true");
    unmount();

    window.localStorage.setItem("td.lang", "en");
    render(<LangProvider><StepListBody info={info} /></LangProvider>);
    expect(screen.getByText("2 adjusted")).toBeTruthy();
  });

  it("shows input files and folds additional data files", () => {
    const info: RunnerInfo = {
      steps: [{ id: "s", tool: "msconvert" }],
      inputs: {
        data: { paths: Array.from({ length: 7 }, (_, i) => `data/${i + 1}.raw`), count: 7 },
        fasta: { paths: ["refs/db.fasta"], count: 1 },
        annotation: { paths: ["refs/labels.csv"], count: 1 },
      },
    };
    render(<LangProvider><StepListBody info={info} /></LangProvider>);
    expect(screen.getByText("data/1.raw")).toBeTruthy();
    expect(screen.getByText("data/3.raw")).toBeTruthy();
    expect(screen.queryByText("data/4.raw")).toBeNull();
    expect(screen.getByText("refs/db.fasta")).toBeTruthy();
    expect(screen.getByText("refs/labels.csv")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "等 4 个文件" }));
    expect(screen.getByText("data/6.raw")).toBeTruthy();
    expect(screen.getByText("data/7.raw")).toBeTruthy();
  });

  it("reports undisplayed paths and the remaining count in English", () => {
    window.localStorage.setItem("td.lang", "en");
    const info: RunnerInfo = {
      steps: [{ id: "s", tool: "msconvert" }],
      inputs: {
        data: { paths: Array.from({ length: 6 }, (_, i) => `data/${i}.raw`), count: 7 },
        fasta: { paths: [], count: 0 },
        annotation: { paths: [], count: 0 },
      },
    };
    render(<LangProvider><StepListBody info={info} /></LangProvider>);
    expect(screen.getByText("Input files")).toBeTruthy();
    expect(screen.getByText("Path unavailable for 1 file")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "1 more file" }));
    expect(screen.getByText("data/5.raw")).toBeTruthy();
    expect(screen.getByText("Path unavailable for 1 file")).toBeTruthy();
  });

  it.each([
    ["zh", "共享数据", "位置未知"],
    ["en", "Shared data", "Location unknown"],
  ])("shows shared and unknown input locations in %s", (lang, shared, unknown) => {
    window.localStorage.setItem("td.lang", lang);
    const info: RunnerInfo = { steps: [], inputs: {
      data: { paths: ["data/sample.raw"], count: 2,
        locations: [{ kind: "unknown", path: "outside.raw" }] },
      fasta: { paths: [], count: 1,
        locations: [{ kind: "shared", path: "refs/library.fasta" }] },
      annotation: { paths: [], count: 0 },
    } };
    render(<LangProvider><StepListBody info={info} /></LangProvider>);
    const block = screen.getByTestId("runner-inputs");
    expect(block.textContent).toContain(shared);
    expect(block.textContent).toContain("refs/library.fasta");
    expect(block.textContent).toContain(unknown);
    expect(block.textContent).toContain("outside.raw");
    expect(block.textContent).not.toContain("unavailable");
    expect(block.textContent).not.toContain("无法显示");
  });
});

describe("StepListBody: multi-graph start (P4-B3 plans[])", () => {
  const step = (id: string, tool: string, params: Record<string, unknown>) =>
    ({ id, tool, display_params: params, valid: true, errors: [] });
  const plans = [
    { tab_id: "tab_a", title: "基线", steps: [step("s1", "stubtool", { threshold: 0.5 })],
      execution_plan: { requires_confirmation: false, implicit_dependencies: [] }, semantic_warnings: [] },
    { tab_id: "tab_b", title: "基线（变体）",
      steps: [step("s1", "stubtool", { threshold: 0.9 }), step("s2", "stubtool", {})],
      execution_plan: { requires_confirmation: true,
        implicit_dependencies: [{ from: "s1", to: "s2", wiring: "ancestor", reason: "database_injection" }] },
      semantic_warnings: [{ severity: "warning", code: "REUSE_MISMATCH", message: "上游已变" }] },
  ];

  it("shows one block per graph with its own steps, parameters, wired inputs and warnings", () => {
    const info: RunnerInfo = {
      steps: [{ ...step("s1", "stubtool", { threshold: 0.5 }), tab_id: "tab_a" }],  // the flat copy is not drawn twice
      tab_ids: ["tab_a", "tab_b"], plans,
    };
    render(<LangProvider><StepListBody info={info} /></LangProvider>);
    const blocks = screen.getAllByTestId("runner-plan");
    expect(blocks.map((b) => b.getAttribute("data-tab-id"))).toEqual(["tab_a", "tab_b"]);
    expect(blocks[0].textContent).toContain("基线（1 步）");
    expect(blocks[1].textContent).toContain("基线（变体）（2 步）");
    expect(blocks[1].textContent).not.toContain("0.5");
    expect(blocks[0].querySelector("[data-testid=runner-plan-implicit]")).toBeNull();
    expect(blocks[1].querySelector("[data-testid=runner-plan-implicit]")!.textContent).toContain("s1 → s2");
    expect(blocks[1].querySelector("[data-testid=runner-plan-warnings]")!.textContent).toContain("REUSE_MISMATCH：上游已变");
  });

  it("an older card with only flat steps still renders as before", () => {
    const info: RunnerInfo = { steps: [step("s1", "stubtool", {})] };
    render(<LangProvider><StepListBody info={info} /></LangProvider>);
    expect(screen.queryByTestId("runner-plans")).toBeNull();
    expect(screen.queryAllByTestId("runner-plan")).toHaveLength(0);
    expect(screen.getByText("全部使用默认值")).toBeTruthy();
  });

  it("shows the inputs belonging to each plan", () => {
    const info: RunnerInfo = { steps: [], plans: plans.map((p, index) => ({
      ...p,
      inputs: {
        data: { paths: [`data/tab-${index}.raw`], count: 1 },
        fasta: { paths: [`refs/tab-${index}.fasta`], count: 1 },
        annotation: { paths: [], count: 0 },
      },
    })) };
    render(<LangProvider><StepListBody info={info} /></LangProvider>);
    const blocks = screen.getAllByTestId("runner-plan");
    expect(within(blocks[0]).getByText("data/tab-0.raw")).toBeTruthy();
    expect(within(blocks[0]).getByText("refs/tab-0.fasta")).toBeTruthy();
    expect(within(blocks[0]).queryByText("data/tab-1.raw")).toBeNull();
    expect(within(blocks[1]).getByText("data/tab-1.raw")).toBeTruthy();
    expect(within(blocks[1]).getByText("refs/tab-1.fasta")).toBeTruthy();
  });
});
