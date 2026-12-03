"use client";

import { useEffect, useState } from "react";

import type { JobsKey, JobsT } from "@/i18n/jobs";
import {
  parseToolEnvelope,
  useAguiEvent,
  type ToolProgressEvent,
} from "@/providers/agui/events";

export const MAX_BASH_TAIL_LINES = 20;

export type BackgroundReceiptInfo = {
  jobId: string | null;
  jobKind: string | null;
  backgroundedAt: string;
};

export type SubagentResultInfo = {
  status: string;
  toolName: string | null;
  questionsCount: number;
};

export type FormattedToolProgress =
  | { kind: "bash"; lines: string[] }
  | { kind: "line"; text: string };

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value);

const nonEmptyString = (value: unknown): string | null =>
  typeof value === "string" && value.trim().length > 0 ? value.trim() : null;

const finiteNumber = (value: unknown): number | null =>
  typeof value === "number" && Number.isFinite(value) ? value : null;

/** Parse a background handoff receipt carrying `backgrounded_at` (L3 3.1 / L4 9.3). */
export const parseBackgroundReceipt = (
  content: unknown,
): BackgroundReceiptInfo | null => {
  const env = parseToolEnvelope(content);
  if (!env) return null;
  const bgAt =
    nonEmptyString(env.backgrounded_at) ??
    (isRecord(env.data) ? nonEmptyString(env.data.backgrounded_at) : null);
  if (!bgAt) return null;
  const ref = isRecord(env.job_ref) ? env.job_ref : null;
  const data = isRecord(env.data) ? env.data : null;
  const jobId =
    (ref ? nonEmptyString(ref.id) : null) ??
    (data ? nonEmptyString(data.run_id) ?? nonEmptyString(data.job_id) : null);
  const jobKind =
    (ref ? nonEmptyString(ref.kind) : null) ??
    (data ? nonEmptyString(data.kind) : null);
  return { jobId, jobKind, backgroundedAt: bgAt };
};

/**
 * Parse a `subagent_result` tool receipt carrying `data.status` (`integrate_tool` profile).
 * Read-only `investigate` receipts omit `data.status` and return `null`.
 */
export const parseSubagentResult = (
  content: unknown,
): SubagentResultInfo | null => {
  const env = parseToolEnvelope(content);
  if (!env || env.kind !== "subagent_result" || !isRecord(env.data)) return null;
  const status = nonEmptyString(env.data.status);
  if (!status) return null;
  const toolName = nonEmptyString(env.data.tool_name);
  const questions = Array.isArray(env.data.questions) ? env.data.questions.length : 0;
  return { status, toolName, questionsCount: questions };
};

/** Parse the sanitized `system_event.subagent_result` summary attached on wake messages. */
export const parseSubagentResultSummary = (
  raw: unknown,
): SubagentResultInfo | null => {
  if (!isRecord(raw)) return null;
  const status = nonEmptyString(raw.status);
  if (!status) return null;
  const toolName = nonEmptyString(raw.tool_name);
  const rawCount = finiteNumber(raw.questions_count);
  const questionsCount = rawCount !== null && rawCount >= 0 ? Math.floor(rawCount) : 0;
  return { status, toolName, questionsCount };
};

const formatRunningStep = (entry: unknown): string | null => {
  if (!isRecord(entry)) return null;
  const tool = nonEmptyString(entry.tool);
  if (!tool) return null;
  const pct = finiteNumber(entry.log_progress_percent);
  return pct !== null ? `${tool} (${Math.round(pct)}%)` : tool;
};

const formatWorkflowProgress = (
  event: ToolProgressEvent,
  t: JobsT,
): FormattedToolProgress | null => {
  const done = finiteNumber(event.steps_finished);
  const total = finiteNumber(event.steps_total);
  if (done === null || total === null || total <= 0) {
    const msg = nonEmptyString(event.message);
    return msg ? { kind: "line", text: msg } : null;
  }
  const running = Array.isArray(event.steps_running)
    ? event.steps_running
        .map(formatRunningStep)
        .filter((s): s is string => s !== null)
    : [];
  if (running.length > 0) {
    return {
      kind: "line",
      text: t("toolProgress.workflowStepsRunning", {
        done,
        total,
        steps: running.join(", "),
      }),
    };
  }
  return { kind: "line", text: t("toolProgress.workflowSteps", { done, total }) };
};

const formatSubagentProgress = (
  event: ToolProgressEvent,
  t: JobsT,
): FormattedToolProgress | null => {
  const round = finiteNumber(event.round);
  if (round !== null && round > 0) {
    const latestTool = nonEmptyString(event.latest_tool);
    const latestStatus = nonEmptyString(event.latest_status);
    if (latestTool) {
      const step = latestStatus ? `${latestTool} · ${latestStatus}` : latestTool;
      return {
        kind: "line",
        text: t("toolProgress.subagentRoundStep", { round, step }),
      };
    }
    return { kind: "line", text: t("toolProgress.subagentRound", { round }) };
  }
  const msg = nonEmptyString(event.message);
  return msg ? { kind: "line", text: msg } : null;
};

const formatBashProgress = (
  event: ToolProgressEvent,
): FormattedToolProgress | null => {
  if (typeof event.message !== "string") return null;
  const rawLines = event.message.replace(/\r\n/g, "\n").split("\n");
  while (rawLines.length > 0 && rawLines[rawLines.length - 1] === "") {
    rawLines.pop();
  }
  if (rawLines.length === 0) return null;
  return { kind: "bash", lines: rawLines.slice(-MAX_BASH_TAIL_LINES) };
};

const formatGenericProgress = (
  event: ToolProgressEvent,
): FormattedToolProgress | null => {
  const msg = nonEmptyString(event.message);
  if (msg) return { kind: "line", text: msg };
  const stage = nonEmptyString(event.status);
  if (!stage) return null;
  const rows = finiteNumber(event.rows);
  const total = finiteNumber(event.total_rows);
  const pct = finiteNumber(event.percent);
  const parts: string[] = [stage];
  if (rows !== null) {
    parts.push(total !== null ? `${rows}/${total}` : String(rows));
  }
  if (pct !== null) parts.push(`${Math.round(pct)}%`);
  return { kind: "line", text: parts.join(" · ") };
};

/** Format a live `tool_progress` payload for display inside the matching tool card. */
export const formatToolProgress = (
  event: ToolProgressEvent,
  t: JobsT,
): FormattedToolProgress | null => {
  const kind = nonEmptyString(event.job_kind);
  if (kind === "subagent") return formatSubagentProgress(event, t);
  if (kind === "bash") return formatBashProgress(event);
  if (kind === "workflow") return formatWorkflowProgress(event, t);
  if (finiteNumber(event.steps_total) !== null) return formatWorkflowProgress(event, t);
  if (finiteNumber(event.round) !== null) return formatSubagentProgress(event, t);
  return formatGenericProgress(event);
};

const STATIC_RESULT_KEYS: Record<string, { plain: JobsKey; named: JobsKey }> = {
  ready_to_register: {
    plain: "subagentResult.readyToRegister",
    named: "subagentResult.readyToRegisterNamed",
  },
  needs_parent: {
    plain: "subagentResult.needsParent",
    named: "subagentResult.needsParentNamed",
  },
  cannot_integrate: {
    plain: "subagentResult.cannotIntegrate",
    named: "subagentResult.cannotIntegrateNamed",
  },
  partial: {
    plain: "subagentResult.partial",
    named: "subagentResult.partialNamed",
  },
};

/** Format a one-line status summary for an `integrate_tool` `subagent_result`. */
export const formatSubagentResultText = (
  result: SubagentResultInfo,
  t: JobsT,
): string => {
  const tool = result.toolName;
  if (result.status === "needs_user") {
    if (result.questionsCount > 0) {
      return tool
        ? t("subagentResult.needsUserCountNamed", { tool, count: result.questionsCount })
        : t("subagentResult.needsUserCount", { count: result.questionsCount });
    }
    return tool
      ? t("subagentResult.needsUserNamed", { tool })
      : t("subagentResult.needsUser");
  }
  const entry = STATIC_RESULT_KEYS[result.status];
  if (entry) {
    return tool ? t(entry.named, { tool }) : t(entry.plain);
  }
  return tool
    ? t("subagentResult.otherNamed", { tool, status: result.status })
    : t("subagentResult.other", { status: result.status });
};

/** Subscribe to live `tool_progress` events matching `toolCallId` while active. */
export const useToolProgress = (
  toolCallId: string | undefined,
  active: boolean,
): ToolProgressEvent | null => {
  const [latest, setLatest] = useState<ToolProgressEvent | null>(null);

  useEffect(() => {
    setLatest(null);
  }, [toolCallId]);

  useEffect(() => {
    if (!active) setLatest(null);
  }, [active]);

  useAguiEvent("tool_progress", (event) => {
    if (!active || !toolCallId || event.tool_call_id !== toolCallId) return;
    setLatest(event);
  });

  return active && toolCallId && latest?.tool_call_id === toolCallId ? latest : null;
};
