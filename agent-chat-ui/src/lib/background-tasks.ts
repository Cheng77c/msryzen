import type { AIMessage, Message, ToolMessage } from "@langchain/langgraph-sdk";

import type { FocusJob } from "@/lib/thread-activity";
import { parseToolEnvelope } from "@/providers/agui/events";

const CONVERSION_JOB_PREFIX = "conversion_";

export const HIDDEN_SYSTEM_EVENT_TYPES = new Set([
  "progress",
  "samples_confirmed",
  "resumed",
]);

export interface SystemEventPayload {
  v?: number;
  kind?: string;
  request_id?: string | null;
  mode?: string | null;
  job_id?: string | null;
  job_kind?: string | null;
  event?: string | null;
  status?: string | null;
  name?: string | null;
  count?: number | null;
  is_last?: boolean | null;
}

const ACTIVE_CONVERSION_STATUSES = new Set([
  "running",
  "converting",
  "pending",
  "queued",
  "preparing",
]);

const TERMINAL_CONVERSION_STATUSES = new Set([
  "converted",
  "completed",
  "failed",
  "cancelled",
  "aborted",
  "interrupted",
  "stopped",
]);

export const LIVE_WORKFLOW_NODE_STATUSES = new Set([
  "RUNNING",
  "QUEUED",
  "PENDING",
  "CANCEL_REQUESTED",
]);

export interface ActiveConversion {
  key: string;
  taskId?: string;
  target: string;
  status: string;
}

export interface JobNodeStateLike {
  node_id?: string | null;
  status?: string | null;
  job_group_id?: string | null;
  root_id?: string | null;
}

export interface BackgroundTaskSummary {
  conversions: ActiveConversion[];
  workflowCount: number;
  sweepCount: number;
  totalCount: number;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function readSystemEvent(
  message: { type?: string; additional_kwargs?: Record<string, unknown> } | null | undefined,
): SystemEventPayload | null {
  if (!message || (message.type !== undefined && message.type !== "human")) {
    return null;
  }
  const extra = message.additional_kwargs;
  if (!isRecord(extra)) return null;
  const ev = extra.system_event;
  if (!isRecord(ev) || typeof ev.kind !== "string") return null;
  return ev as SystemEventPayload;
}

function basename(pathValue: unknown): string {
  if (typeof pathValue !== "string") return "";
  const cleaned = pathValue.trim().replaceAll("\\", "/");
  if (!cleaned) return "";
  const base = cleaned.split("/").pop() ?? "";
  return base === "." || base === ".." ? "" : base;
}

function stringField(record: Record<string, unknown>, key: string): string {
  const val = record[key];
  return typeof val === "string" ? val.trim() : "";
}

function parseConversionWakeNotice(
  message: Message,
  trackedTaskIds: ReadonlySet<string>,
): { taskId: string; status: string } | null {
  const ev = readSystemEvent(message);
  if (!ev || ev.kind !== "run_wake" || ev.job_kind !== "conversion") {
    return null;
  }
  if (typeof ev.event === "string" && HIDDEN_SYSTEM_EVENT_TYPES.has(ev.event)) {
    return null;
  }
  const taskId = typeof ev.job_id === "string" ? ev.job_id.trim() : "";
  const status = typeof ev.status === "string" ? ev.status.trim().toLowerCase() : "";
  if (
    !taskId ||
    !taskId.startsWith(CONVERSION_JOB_PREFIX) ||
    taskId.length > 128 ||
    !trackedTaskIds.has(taskId) ||
    !TERMINAL_CONVERSION_STATUSES.has(status)
  ) {
    return null;
  }
  return { taskId, status };
}

/**
 * Derive still-active background library conversions (`convert_library`) from the
 * conversation timeline, clearing any entry whose terminal receipt or validated
 * `run_wake` `conversion_result` notice has already arrived.
 */
export function extractActiveConversions(
  messages: readonly Message[] | undefined,
): ActiveConversion[] {
  if (!messages || messages.length === 0) return [];
  const callsById = new Map<string, Record<string, unknown>>();
  const trackedTaskIds = new Set<string>();
  const active = new Map<string, ActiveConversion>();

  for (let i = 0; i < messages.length; i += 1) {
    const m = messages[i];
    if (m.type === "ai") {
      for (const tc of (m as AIMessage).tool_calls ?? []) {
        if (tc.id && isRecord(tc.args)) {
          callsById.set(tc.id, tc.args);
        }
      }
      continue;
    }
    if (m.type === "human") {
      const wake = parseConversionWakeNotice(m, trackedTaskIds);
      if (wake) active.delete(wake.taskId);
      continue;
    }
    if (m.type !== "tool") continue;
    const tm = m as ToolMessage;
    if (tm.name !== "convert_library" || tm.status === "error") continue;
    const envelope = parseToolEnvelope(tm.content);
    if (!envelope) continue;
    const data = isRecord(envelope.data) ? envelope.data : {};
    const args = tm.tool_call_id ? (callsById.get(tm.tool_call_id) ?? {}) : {};
    const taskId =
      stringField(envelope, "task_id") ||
      stringField(data, "task_id") ||
      stringField(args, "task_id");
    const status = (
      stringField(envelope, "status") || stringField(data, "status")
    ).toLowerCase();
    const target =
      basename(
        stringField(envelope, "output_path") ||
          stringField(data, "output_path") ||
          stringField(args, "output_path") ||
          stringField(envelope, "source_path") ||
          stringField(data, "source_path") ||
          stringField(args, "source_path"),
      );
    const key = taskId || (target ? `target:${target}` : `call:${tm.tool_call_id || i}`);

    if (
      envelope.ok === true &&
      (envelope.kind === "submission" || ACTIVE_CONVERSION_STATUSES.has(status))
    ) {
      if (taskId) trackedTaskIds.add(taskId);
      active.set(key, {
        key,
        taskId: taskId || undefined,
        target,
        status: status || "running",
      });
      continue;
    }

    const cancelledCode = stringField(envelope, "error_code") === "CANCELLED";
    if (TERMINAL_CONVERSION_STATUSES.has(status) || cancelledCode) {
      if (taskId && trackedTaskIds.has(taskId)) {
        active.delete(taskId);
        trackedTaskIds.delete(taskId);
      } else if (!taskId && target) {
        for (const [entryKey, entry] of active.entries()) {
          if (entry.target === target) {
            active.delete(entryKey);
            if (entry.taskId) trackedTaskIds.delete(entry.taskId);
          }
        }
      } else if (cancelledCode && active.has(key)) {
        active.delete(key);
      }
    }
  }

  return Array.from(active.values());
}

export function countActiveWorkflowTasks(
  jobNodeStates: Iterable<JobNodeStateLike> | undefined,
): number {
  const states = Array.from(jobNodeStates ?? []);
  // Pipeline/workflow submissions insert a synthetic sentinel entry with
  // `node_id === job_group_id` whose `/api/job-group` poll expands child steps
  // under their own node_ids, leaving the sentinel at its initial PENDING status
  // forever; exclude sentinels when counting real steps.
  const realNodes = states.filter(
    (s) => !(s.node_id && s.job_group_id && s.node_id === s.job_group_id),
  );
  return realNodes.filter((s) =>
    s.status ? LIVE_WORKFLOW_NODE_STATUSES.has(s.status.toUpperCase()) : false,
  ).length;
}

/**
 * Derive post-stop banner summary counts and conversion targets from `focus.jobs`.
 */
export function summarizeBackgroundTasks(
  jobs: readonly FocusJob[],
): BackgroundTaskSummary {
  const conversions: ActiveConversion[] = [];
  let workflowCount = 0;
  let sweepCount = 0;
  let totalCount = 0;
  for (const job of jobs) {
    if (job.state !== "QUEUED" && job.state !== "RUNNING") continue;
    totalCount += 1;
    if (job.kind === "conversion") {
      conversions.push({
        key: job.id,
        taskId: job.id,
        target: (job.label ?? "").trim(),
        status: job.state.toLowerCase(),
      });
    } else if (job.kind === "workflow") {
      workflowCount += 1;
    } else if (job.kind === "autosearch") {
      sweepCount += 1;
    }
  }
  return { conversions, workflowCount, sweepCount, totalCount };
}
