import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { LangProvider } from "@/i18n";
import type { CycleProgress, SweepStatus, TrialsView } from "@/lib/sweep-types";
import { jointStatus, trialsView } from "./fixtures.test";
import { bestComparison, overallProgress, runningTrial } from "./progress-model";
import { RunStatusBand } from "./run-status";

const now = Date.parse("2026-11-17T09:00:00Z");
const ago = (seconds: number) => new Date(now - seconds * 1000).toISOString();

const progress = (over: Partial<CycleProgress> = {}): CycleProgress => ({
  phase: "cycle", cycle_id: 4,
  stages: ["gap", "hypothesize", "design", "acquire", "execute", "reflect"],
  stages_done: ["gap", "hypothesize", "design", "acquire"], stage_current: "execute",
  stage_since: ago(95), block: "toppic", trials_planned: 3, trials_done: 1,
  trial_changes: [{ "toppic.num_shift": 1 }, { "toppic.num_shift": 2, "toppic.max_shift": 500 }, { "topfd.use_msdeconv": true }],
  ...over,
});

function running(over: Partial<SweepStatus> = {}): SweepStatus {
  return jointStatus({ heartbeat_at: ago(20), cycle_progress: progress(), ...over });
}

function show(status: SweepStatus, stateWord: string | null = null, trials: TrialsView | null = null) {
  return render(<LangProvider><RunStatusBand status={status} stateWord={stateWord} trials={trials} /></LangProvider>);
}

beforeEach(() => {
  vi.spyOn(Date, "now").mockReturnValue(now);
  localStorage.setItem("td.lang", "zh");
});
afterEach(() => {
  cleanup();
  localStorage.clear();
  vi.restoreAllMocks();
});

describe("run status badge", () => {
  it("shows a live run with a pulse and the time since its last heartbeat", () => {
    const view = show(running(), "运行中 · 第 4 轮");
    const band = screen.getByTestId("run-status-band");
    expect(band).toHaveAttribute("data-tone", "run");
    expect(screen.getByTestId("run-state")).toHaveTextContent("运行中 · 第 4 轮");
    expect(view.container.querySelector("[class*=\"animate-ping\"]")).not.toBeNull();
    expect(screen.getByTestId("run-updated")).toHaveTextContent("最后更新 20 秒前");
    expect(screen.queryByTestId("run-maybe-stopped")).not.toBeInTheDocument();
  });

  it("marks a run without a heartbeat for over two minutes as possibly stopped", () => {
    const view = show(running({ heartbeat_at: ago(121) }));
    expect(screen.getByTestId("run-status-band")).toHaveAttribute("data-tone", "warn");
    expect(screen.getByTestId("run-maybe-stopped")).toHaveTextContent("可能已停止");
    expect(screen.getByTestId("run-updated")).toHaveTextContent("最后更新 2 分钟前");
    expect(view.container.querySelector("[class*=\"animate-ping\"]")).toBeNull();
  });

  it("does not call a run stopped at exactly two minutes", () => {
    show(running({ heartbeat_at: ago(120) }));
    expect(screen.queryByTestId("run-maybe-stopped")).not.toBeInTheDocument();
  });

  it("says so when no heartbeat has been recorded", () => {
    show(running({ heartbeat_at: null }));
    expect(screen.getByTestId("run-updated")).toHaveTextContent("暂无心跳");
    expect(screen.queryByTestId("run-maybe-stopped")).not.toBeInTheDocument();
  });

  it.each([
    ["COMPLETED", "done"], ["INTERRUPTED", "bad"], ["ABORTED", "bad"],
    ["PAUSED", "warn"], ["CREATED", "idle"],
  ] as const)("colors %s as %s and hides heartbeat text", (state, tone) => {
    show(jointStatus({ state, heartbeat_at: ago(900), cycle_progress: null }));
    expect(screen.getByTestId("run-status-band")).toHaveAttribute("data-tone", tone);
    expect(screen.queryByTestId("run-updated")).not.toBeInTheDocument();
    expect(screen.queryByTestId("run-maybe-stopped")).not.toBeInTheDocument();
  });

  it("uses the English wording", () => {
    localStorage.setItem("td.lang", "en");
    show(running({ heartbeat_at: ago(130) }));
    expect(screen.getByTestId("run-updated")).toHaveTextContent("Updated 2 minutes ago");
    expect(screen.getByTestId("run-maybe-stopped")).toHaveTextContent("May have stopped");
    expect(screen.getByTestId("overall-progress")).toHaveTextContent("Overall progress · Round 4 of 20");
  });
});

describe("overall progress", () => {
  it("counts finished rounds against the round limit", () => {
    show(running());
    expect(screen.getByTestId("overall-progress")).toHaveTextContent("第 4 / 20 轮");
    expect(screen.getByTestId("overall-pct")).toHaveTextContent("15%");
    expect(screen.getByRole("progressbar", { name: "整体进度" })).toHaveAttribute("aria-valuenow", "15");
  });

  it("shows only the round number and the time used when there is no round limit", () => {
    show(running({
      budget: { max_cpu_hours: 24, max_wall_clock_hours: 6, max_cycles: null },
      wall_clock: { used_hours: 1.5, max_hours: 6 },
    }));
    const overall = screen.getByTestId("overall-progress");
    expect(overall).toHaveTextContent("第 4 轮");
    expect(screen.queryByTestId("overall-pct")).not.toBeInTheDocument();
    expect(screen.queryByRole("progressbar", { name: "整体进度" })).not.toBeInTheDocument();
    expect(overall).not.toHaveTextContent("%");
    expect(overall).toHaveTextContent("已用 1 小时 30 分（上限 6 小时）");
  });

  it("shows no bar when nothing bounds the run", () => {
    show(running({ budget: null, wall_clock: null }));
    expect(screen.queryByRole("progressbar", { name: "整体进度" })).not.toBeInTheDocument();
    expect(screen.queryByTestId("overall-pct")).not.toBeInTheDocument();
    expect(screen.getByTestId("overall-progress")).toHaveTextContent("第 4 轮");
  });

  it("fills a completed run", () => {
    show(jointStatus({ state: "COMPLETED", cycles_total: 6, cycles_completed: 6, latest_cycle_id: 6, cycle_progress: null }));
    expect(screen.getByTestId("overall-pct")).toHaveTextContent("100%");
    expect(screen.getByTestId("overall-progress")).toHaveTextContent("共完成 6 轮");
  });

  it("reports the baseline while no round has started", () => {
    show(running({ cycles_total: 0, cycles_completed: 0, latest_cycle_id: null, cycle_progress: progress({ phase: "baseline", cycle_id: null }) }));
    expect(screen.getByTestId("overall-progress")).toHaveTextContent("基线搜索中");
  });
});

describe("round steps", () => {
  it("marks finished, current and pending steps and shows the trial count", () => {
    show(running());
    const steps = within(screen.getByTestId("round-progress")).getAllByRole("listitem");
    expect(steps.map((s) => s.getAttribute("data-step"))).toEqual(["done", "done", "done", "done", "current", "todo"]);
    expect(steps[4]).toHaveAttribute("aria-current", "step");
    expect(steps[4]).toHaveTextContent("运行试验");
    expect(screen.getByTestId("round-progress")).toHaveTextContent("第 4 轮进度");
    expect(screen.getByTestId("round-progress")).toHaveTextContent("本步已进行 1 分钟");
    const trials = screen.getByTestId("trial-progress");
    expect(trials).toHaveTextContent("试验 2 / 3");
    expect(within(trials).getByRole("progressbar")).toHaveAttribute("aria-valuenow", "33");
    expect(trials).toHaveTextContent("正在运行：toppic.num_shift = 2, toppic.max_shift = 500");
  });

  it("hides the trial count before candidates are chosen", () => {
    show(running({ cycle_progress: progress({
      stages_done: ["gap"], stage_current: "hypothesize", trials_planned: null, trials_done: 0, trial_changes: [], block: null,
    }) }));
    expect(screen.queryByTestId("trial-progress")).not.toBeInTheDocument();
    expect(within(screen.getByTestId("round-progress")).getAllByRole("listitem")[1]).toHaveAttribute("data-step", "current");
  });

  it("keeps an unknown stage name readable", () => {
    show(running({ cycle_progress: progress({
      stages: ["gap", "refine"], stages_done: ["gap"], stage_current: "refine", trials_planned: null, trial_changes: [],
    }) }));
    expect(within(screen.getByTestId("round-progress")).getAllByRole("listitem")[1]).toHaveTextContent("refine");
  });

  it.each([
    ["baseline", "正在运行基线搜索"],
    ["between", "正在准备下一轮"],
    ["wrapup", "留出验证"],
  ] as const)("describes the %s phase", (phase, text) => {
    show(running({ cycle_progress: progress({ phase }) }));
    expect(screen.getByTestId("round-progress")).toHaveTextContent(text);
    expect(screen.queryByTestId("trial-progress")).not.toBeInTheDocument();
  });

  it("is absent for finished runs and for backends without the field", () => {
    show(jointStatus({ state: "COMPLETED", cycle_progress: progress() }));
    expect(screen.queryByTestId("round-progress")).not.toBeInTheDocument();
    cleanup();
    show(running({ cycle_progress: undefined }));
    expect(screen.queryByTestId("round-progress")).not.toBeInTheDocument();
  });
});

describe("best result card", () => {
  it("shows the gain over the default in the success color", () => {
    show(running({ baseline_pfm: 50, best_proteoform_pass_count: 54 }), null, trialsView());
    expect(screen.getByTestId("best-default")).toHaveTextContent("50");
    expect(screen.getByTestId("best-current")).toHaveTextContent("54");
    expect(screen.getByTestId("best-current")).toHaveClass("text-success");
    expect(screen.getByTestId("best-delta")).toHaveTextContent("较默认 +4（+8%）");
    expect(screen.getByTestId("best-delta")).toHaveClass("text-success");
  });

  it("does not color a result that is no better than the default", () => {
    show(running({ baseline_pfm: 50, best_proteoform_pass_count: 50 }));
    expect(screen.getByTestId("best-current")).not.toHaveClass("text-success");
    expect(screen.getByTestId("best-delta")).toHaveTextContent("尚未超过默认配置");
  });

  it("labels the final configuration once the run is complete and lists what differs", () => {
    show(jointStatus({ state: "COMPLETED", cycle_progress: null, baseline_pfm: 30, best_proteoform_pass_count: 50 }), null, trialsView());
    const card = screen.getByTestId("best-card");
    expect(card).toHaveTextContent("最佳配置");
    expect(card).toHaveTextContent("与默认配置的差异");
    expect(card).toHaveTextContent("topfd.max_charge = 40");
  });

  it("is absent when neither number exists", () => {
    show(running({ baseline_pfm: null, best_proteoform_pass_count: null }));
    expect(screen.queryByTestId("best-card")).not.toBeInTheDocument();
  });
});

describe("progress model", () => {
  it("measures a paused run by finished rounds", () => {
    const o = overallProgress(jointStatus({ state: "PAUSED", cycles_total: 5, cycles_completed: 4, latest_cycle_id: 5 }));
    expect(o).toMatchObject({ kind: "roundOf", n: 4, max: 20, pct: 20 });
  });

  it("gives no percentage from the time budget", () => {
    const o = overallProgress(jointStatus({
      budget: { max_cpu_hours: 1, max_wall_clock_hours: 1, max_cycles: null }, wall_clock: { used_hours: 3, max_hours: 1 },
    }));
    expect(o.pct).toBeNull();
    expect(o.budget).toEqual({ used: 3, max: 1 });
  });

  it("has no comparison without any count and none of the diffs without a trial list", () => {
    expect(bestComparison(jointStatus({ baseline_pfm: null, best_proteoform_pass_count: null }), null)).toBeNull();
    expect(bestComparison(jointStatus(), null)?.changes).toEqual([]);
  });

  it("names the running trial only while trials are running", () => {
    expect(runningTrial(progress({ stage_current: "reflect" }))).toBeNull();
    expect(runningTrial(progress({ trials_done: 3 }))).toBeNull();
    expect(runningTrial(progress({ trials_done: 0 }))).toBe("toppic.num_shift = 1");
  });
});
