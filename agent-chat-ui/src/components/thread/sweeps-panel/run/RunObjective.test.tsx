import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { LangProvider } from "@/i18n";
import type { SweepObjective, SweepResults, SweepStatus, Trial, TrialsView } from "@/lib/sweep-types";
import { cycles, finishedResults, inputs, jointStatus } from "./fixtures.test";
import { RoundList } from "./round-list";
import { RunStatusBand } from "./run-status";
import { toRunView } from "./run-view";

vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));

const now = Date.parse("2026-11-17T09:00:00Z");

beforeEach(() => {
  vi.spyOn(Date, "now").mockReturnValue(now);
  localStorage.setItem("td.lang", "zh");
  Element.prototype.scrollIntoView ??= () => {};
});

afterEach(() => {
  cleanup();
  localStorage.clear();
  vi.restoreAllMocks();
});

function showBand(
  status: SweepStatus,
  trials: TrialsView | null = null,
  results: SweepResults | null = null,
) {
  return render(
    <LangProvider>
      <RunStatusBand status={status} stateWord={null} trials={trials} results={results} />
    </LangProvider>,
  );
}

describe("AutoSearch objective display and best-result card", () => {
  it.each([
    ["zh", "balanced", "综合"],
    ["zh", "depth", "深度"],
    ["zh", "annotation", "修饰解释"],
    ["en", "balanced", "Balanced"],
    ["en", "depth", "Depth"],
    ["en", "annotation", "PTM annotation"],
  ] as const)("renders objective label %s / %s -> %s", (lang, objective, expected) => {
    localStorage.setItem("td.lang", lang);
    showBand(jointStatus({ objective }));
    expect(screen.getByTestId("run-objective")).toHaveTextContent(expected);
  });

  it("shows both proteoforms and named-PTM proteoforms lines and annotation adoption copy (zh)", () => {
    const status = jointStatus({
      state: "COMPLETED",
      objective: "annotation",
      baseline_pfm: 32,
      best_proteoform_pass_count: 32,
      baseline_named_ptm: 0,
      incumbent_named_ptm: 7,
      decision: "tuned",
      adopted_by: "annotation",
      heldout_annotation_paired: { gained: 7, lost: 0, delta: 7, z: 2.65, p_gain: 0.0078, p_loss: 1, p_two_sided: 0.0156 },
      cycle_progress: null,
    });
    showBand(status);
    expect(screen.getByTestId("best-default")).toHaveTextContent("32");
    expect(screen.getByTestId("best-current")).toHaveTextContent("32");
    expect(screen.getByTestId("best-named-ptm-default")).toHaveTextContent("0");
    expect(screen.getByTestId("best-named-ptm-current")).toHaveTextContent("7");
    const delta = screen.getByTestId("best-delta");
    expect(delta).toHaveTextContent("留出集具名 PTM +7（p=0.0078），已采纳该配置");
    expect(delta).not.toHaveTextContent("尚未超过默认配置");
    expect(delta).toHaveClass("text-success");
  });

  it("replaces 'Not yet above the default configuration' when adopted via annotation (en)", () => {
    localStorage.setItem("td.lang", "en");
    const status = jointStatus({
      state: "COMPLETED",
      objective: "balanced",
      baseline_pfm: 32,
      best_proteoform_pass_count: 32,
      baseline_named_ptm: 0,
      incumbent_named_ptm: 7,
      decision: "tuned",
      adopted_by: "annotation",
      heldout_annotation_paired: { gained: 7, lost: 0, delta: 7, z: 2.65, p_gain: 0.0078, p_loss: 1, p_two_sided: 0.0156 },
      cycle_progress: null,
    });
    showBand(status);
    const delta = screen.getByTestId("best-delta");
    expect(delta).toHaveTextContent("Named PTMs +7 on the held-out half (p=0.0078); configuration adopted");
    expect(delta).not.toHaveTextContent("Not yet above the default configuration");
  });

  it("shows depth adoption path when finished and adopted via depth", () => {
    const res = finishedResults("tuned");
    const status = jointStatus({
      state: "COMPLETED",
      objective: "depth",
      baseline_pfm: 30,
      best_proteoform_pass_count: 45,
      baseline_named_ptm: 0,
      incumbent_named_ptm: 0,
      decision: "tuned",
      adopted_by: "depth",
      heldout_paired: { gained: 13, lost: 2, delta: 11, z: 2.8, p_gain: 0.004, p_loss: 0.99, p_two_sided: 0.008 },
      cycle_progress: null,
    });
    showBand(status, null, res);
    expect(screen.getByTestId("best-delta")).toHaveTextContent("留出集鉴定深度 +11（p=0.004），已采纳该配置");
  });
});

function objectiveTrials(): Trial[] {
  // Round 1: tied PFM (50 -> 50), named PTM 0 -> 7 (improves balanced & annotation, not depth).
  // Round 2: slight depth drop within tolerance (50 -> 49), named PTM 7 -> 11 (improves annotation only).
  // Round 3: no improvement in any objective (50 -> 50, named PTM unchanged).
  return [
    {
      trial_id: "t-base", cycle_id: 0, config: { toppic: {} }, split: "A",
      status: "ok", pfm: 50, named_ptm_count: 0, role: "baseline",
    },
    {
      trial_id: "t-r1", cycle_id: 1, config: { toppic: { variable_ptms: "acetyl" } }, split: "A",
      status: "ok", pfm: 50, named_ptm_count: 7, role: "explore", parent_id: "t-base",
      paired: { ref: "t-base", gained: 0, lost: 0, delta: 0, z: 0, p_gain: 1, p_loss: 1, p_two_sided: 1 },
    },
    {
      trial_id: "t-r2", cycle_id: 2, config: { toppic: { variable_ptms: "acetyl+methyl" } }, split: "A",
      status: "ok", pfm: 49, named_ptm_count: 11, role: "explore", parent_id: "t-r1",
      paired: { ref: "t-r1", gained: 0, lost: 1, delta: -1, z: -1, p_gain: 1, p_loss: 0.5, p_two_sided: 1 },
    },
    {
      trial_id: "t-r3", cycle_id: 3, config: { toppic: { mass_error_tolerance: 5 } }, split: "A",
      status: "ok", pfm: 49, named_ptm_count: 11, role: "explore", parent_id: "t-r2",
      paired: { ref: "t-r2", gained: 0, lost: 0, delta: 0, z: 0, p_gain: 1, p_loss: 1, p_two_sided: 1 },
    },
  ];
}

describe("fold label counts improvement by run objective", () => {
  it.each([
    ["depth", "第 1–3 轮 · 3 轮无改进"],
    ["balanced", "第 2–3 轮 · 2 轮无改进"],
    ["annotation", null],
  ] as [SweepObjective, string | null][])(
    "objective=%s folds quiet rounds as %s",
    (objective, expectedFold) => {
      const view = toRunView(
        inputs({
          status: jointStatus({
            state: "COMPLETED",
            objective,
            baseline_pfm: 50,
            incumbent_id: "t-r2",
            scheduler: null,
          }),
          cycles: cycles(3, false),
          trials: { trials: objectiveTrials(), effects: [], evidence: {}, selection_split: "A" },
          results: null,
        }),
      );
      render(
        <LangProvider>
          <RoundList
            runId="as-obj"
            view={view}
            state="COMPLETED"
            loading={false}
            selected={null}
            onSelect={() => {}}
            hovered={null}
            onHover={() => {}}
            onSteered={() => {}}
            onRetried={() => {}}
          />
        </LangProvider>,
      );
      if (expectedFold === null) {
        expect(screen.queryByTestId("fold-row")).toBeNull();
      } else {
        expect(screen.getByTestId("fold-row")).toHaveTextContent(expectedFold);
      }
    },
  );
});
