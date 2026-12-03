import { describe, expect, it } from "vitest";

import type { JobsKey, JobsT } from "@/i18n/jobs";
import type { ToolProgressEvent } from "@/providers/agui/events";
import {
  formatSubagentResultText,
  formatToolProgress,
  MAX_BASH_TAIL_LINES,
  parseBackgroundReceipt,
  parseSubagentResult,
  parseSubagentResultSummary,
} from "./tool-progress";

const ZH_STUB: Record<JobsKey, string> = {
  "dock.tab.jobs": "后台作业",
  "jobs.title": "后台作业",
  "jobs.empty": "",
  "jobs.willWake": "",
  "jobs.noWake": "",
  "jobs.elapsed": "",
  "jobs.kind.workflow": "",
  "jobs.kind.conversion": "",
  "jobs.kind.autosearch": "",
  "jobs.kind.bash": "",
  "jobs.kind.subagent": "",
  "jobs.kind.other": "",
  "jobs.state.QUEUED": "",
  "jobs.state.RUNNING": "",
  "jobs.state.NEEDS_DECISION": "",
  "jobs.state.CANCEL_REQUESTED": "",
  "jobs.state.COMPLETED": "",
  "jobs.state.FAILED": "",
  "jobs.state.CANCELLED": "",
  "jobs.state.INTERRUPTED": "",
  "jobs.state.PAUSED": "",
  "jobs.state.AWAITING_APPROVAL": "",
  "jobs.state.unknown": "",
  "jobs.action.log": "",
  "jobs.action.closeLog": "",
  "jobs.action.cancel": "",
  "jobs.cancel.confirm": "",
  "jobs.cancel.abort": "",
  "jobs.cancel.confirmPrompt": "",
  "jobs.cancel.failed": "",
  "jobs.cancel.done": "",
  "jobs.log.title": "",
  "jobs.log.loading": "",
  "jobs.log.empty": "",
  "jobs.log.error": "",
  "jobs.log.done": "",
  "legacy.title": "",
  "legacy.body": "",
  "legacy.listLabel": "",
  "legacy.versionRow": "",
  "legacy.versionUnknown": "",
  "legacy.action.delete": "",
  "legacy.action.defer": "",
  "legacy.action.deleting": "",
  "legacy.deleteFailed": "",
  "legacy.deleteDone": "",
  "workspace.locked": "",
  "composer.addDataDir": "",
  "composer.addDataDirDesc": "",
  "toolProgress.subagentRound": "第 {round} 轮",
  "toolProgress.subagentRoundStep": "第 {round} 轮 · {step}",
  "toolProgress.workflowSteps": "已完成 {done}/{total} 步",
  "toolProgress.workflowStepsRunning": "已完成 {done}/{total} 步 · 进行中：{steps}",
  "toolProgress.backgrounded": "已转入后台",
  "toolProgress.viewInJobs": "查看后台作业",
  "subagentResult.readyToRegister": "已可注册，等待批准",
  "subagentResult.readyToRegisterNamed": "{tool}：已可注册，等待批准",
  "subagentResult.needsUser": "需要确认信息",
  "subagentResult.needsUserNamed": "{tool}：需要确认信息",
  "subagentResult.needsUserCount": "需要回答 {count} 个问题",
  "subagentResult.needsUserCountNamed": "{tool}：需要回答 {count} 个问题",
  "subagentResult.needsParent": "需要主代理继续处理",
  "subagentResult.needsParentNamed": "{tool}：需要主代理继续处理",
  "subagentResult.cannotIntegrate": "无法完成集成",
  "subagentResult.cannotIntegrateNamed": "{tool}：无法完成集成",
  "subagentResult.partial": "部分完成",
  "subagentResult.partialNamed": "{tool}：部分完成",
  "subagentResult.other": "子代理已结束（{status}）",
  "subagentResult.otherNamed": "{tool}：已结束（{status}）",
};

const tZh: JobsT = (key, params) => {
  let out = ZH_STUB[key];
  if (params) {
    for (const [k, v] of Object.entries(params)) {
      out = out.replaceAll(`{${k}}`, String(v));
    }
  }
  return out;
};

describe("tool-progress parsers and formatters", () => {
  it("parses background receipt with backgrounded_at and job_ref", () => {
    const raw = JSON.stringify({
      ok: true,
      status: "background",
      job_ref: { id: "run-123", kind: "bash" },
      backgrounded_at: "2026-11-25T10:00:00Z",
    });
    expect(parseBackgroundReceipt(raw)).toEqual({
      jobId: "run-123",
      jobKind: "bash",
      backgroundedAt: "2026-11-25T10:00:00Z",
    });
    expect(parseBackgroundReceipt(JSON.stringify({ ok: true, status: "done" }))).toBeNull();
    expect(parseBackgroundReceipt("plain text")).toBeNull();
  });

  it("distinguishes integrate_tool subagent_result from investigate receipts", () => {
    const integrate = JSON.stringify({
      ok: true,
      kind: "subagent_result",
      data: {
        status: "needs_user",
        tool_name: "flashdeconv",
        questions: [{ question: "q1" }, { question: "q2" }],
      },
    });
    expect(parseSubagentResult(integrate)).toEqual({
      status: "needs_user",
      toolName: "flashdeconv",
      questionsCount: 2,
    });

    const investigate = JSON.stringify({
      ok: true,
      kind: "subagent_result",
      data: { summary: "done", findings: [], iterations: 3, stopped_by: "done" },
    });
    expect(parseSubagentResult(investigate)).toBeNull();
  });

  it("parses sanitized wake subagent_result summary", () => {
    expect(
      parseSubagentResultSummary({
        status: "ready_to_register",
        tool_name: "toppic",
        questions_count: 0,
      }),
    ).toEqual({ status: "ready_to_register", toolName: "toppic", questionsCount: 0 });
    expect(parseSubagentResultSummary({ tool_name: "toppic" })).toBeNull();
    expect(parseSubagentResultSummary(null)).toBeNull();
  });

  it("formats subagent, bash (20-line cap), workflow, and conversion progress", () => {
    const sub: ToolProgressEvent = {
      event: "tool_progress",
      tool_call_id: "tc-1",
      job_kind: "subagent",
      round: 4,
      max_rounds: 30,
      latest_tool: "bash",
      latest_status: "exit_1",
    };
    expect(formatToolProgress(sub, tZh)).toEqual({
      kind: "line",
      text: "第 4 轮 · bash · exit_1",
    });

    const subNoStep: ToolProgressEvent = {
      event: "tool_progress",
      tool_call_id: "tc-1",
      job_kind: "subagent",
      round: 1,
    };
    expect(formatToolProgress(subNoStep, tZh)).toEqual({
      kind: "line",
      text: "第 1 轮",
    });

    const bash: ToolProgressEvent = {
      event: "tool_progress",
      tool_call_id: "tc-2",
      job_kind: "bash",
      message: Array.from({ length: 30 }, (_, i) => `l${i + 1}`).join("\n") + "\n",
    };
    const formattedBash = formatToolProgress(bash, tZh);
    expect(formattedBash?.kind).toBe("bash");
    if (formattedBash?.kind === "bash") {
      expect(formattedBash.lines).toHaveLength(MAX_BASH_TAIL_LINES);
      expect(formattedBash.lines[0]).toBe("l11");
      expect(formattedBash.lines[19]).toBe("l30");
    }

    const wf: ToolProgressEvent = {
      event: "tool_progress",
      tool_call_id: "tc-3",
      job_kind: "workflow",
      steps_finished: 1,
      steps_total: 4,
      steps_running: [{ tool: "TopPIC", log_progress_percent: 62.4 }],
    };
    expect(formatToolProgress(wf, tZh)).toEqual({
      kind: "line",
      text: "已完成 1/4 步 · 进行中：TopPIC (62%)",
    });

    const conv: ToolProgressEvent = {
      event: "tool_progress",
      tool_call_id: "tc-4",
      job_kind: "conversion",
      status: "converting",
      rows: 50,
      total_rows: 100,
      percent: 50,
    };
    expect(formatToolProgress(conv, tZh)).toEqual({
      kind: "line",
      text: "converting · 50/100 · 50%",
    });
  });

  it("formats status sentences for all integrate_tool result statuses", () => {
    expect(
      formatSubagentResultText({ status: "ready_to_register", toolName: "toppic", questionsCount: 0 }, tZh),
    ).toBe("toppic：已可注册，等待批准");
    expect(
      formatSubagentResultText({ status: "needs_user", toolName: "toppic", questionsCount: 2 }, tZh),
    ).toBe("toppic：需要回答 2 个问题");
    expect(
      formatSubagentResultText({ status: "needs_user", toolName: null, questionsCount: 0 }, tZh),
    ).toBe("需要确认信息");
    expect(
      formatSubagentResultText({ status: "needs_parent", toolName: "toppic", questionsCount: 0 }, tZh),
    ).toBe("toppic：需要主代理继续处理");
    expect(
      formatSubagentResultText({ status: "cannot_integrate", toolName: "toppic", questionsCount: 0 }, tZh),
    ).toBe("toppic：无法完成集成");
    expect(
      formatSubagentResultText({ status: "partial", toolName: "toppic", questionsCount: 0 }, tZh),
    ).toBe("toppic：部分完成");
    expect(
      formatSubagentResultText({ status: "custom_state", toolName: null, questionsCount: 0 }, tZh),
    ).toBe("子代理已结束（custom_state）");
  });
});
