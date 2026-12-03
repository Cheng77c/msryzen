// Goal API client and whitelist payload types matching L7 §6.6.
import { apiError } from "@/lib/api-error";
import { resolveBrowserApiBase } from "@/lib/backend-url";

export type GoalStatus =
  | "active"
  | "paused"
  | "budget_paused"
  | "waiting_user"
  | "complete"
  | "complete_with_gaps"
  | "impossible"
  | "ended";

export type GoalPauseCause = "user" | "stop" | "model_unavailable" | "turn_errors";

export type GoalWaitKind =
  | "confirm_closure"
  | "confirm_ledger"
  | "needs_user"
  | "sample_manifest"
  | "no_progress"
  | "repeat_call"
  | "verify_repeat"
  | "empty_turns";

export type GoalClosureLabel = "complete" | "complete_with_gaps" | "impossible";
export type GoalRequirementStatus = "open" | "proven" | "needs_user" | "failed" | "missing";
export type GoalVerificationResult = "passed" | "needs_user" | "failed" | "superseded" | "void";

export interface GoalVerificationFailure {
  req_id?: string | null;
  code: string;
  detail?: string;
  evidence_idx?: number | null;
}

export interface GoalWait {
  kind: GoalWaitKind;
  params: {
    names?: string[];
    proposed_label?: GoalClosureLabel | string;
    failures?: string[];
    [key: string]: unknown;
  } | null;
}

export interface GoalBudget {
  max_turns: number | null;
  max_hours: number | null;
  max_turn_calls?: number | null;
  max_tokens?: number | null;
}

export type GoalLedgerCheck = "run" | "artifact" | "replay" | "judgment";
export type GoalLedgerSource = "objective" | "implied" | "user";
export type GoalLedgerAddedBy = "agent" | "user" | "platform";

export interface GoalLedgerItem {
  id: string;
  excerpt: string;
  source?: GoalLedgerSource;
  check: string;
  acceptance?: string;
  added_by?: GoalLedgerAddedBy;
  ambiguous?: boolean;
  interpretations?: string[];
  status: GoalRequirementStatus | string;
  last_failures: (string | GoalVerificationFailure)[];
}

export interface GoalLedgerPendingChange {
  id?: string;
  req_id?: string;
  op?: string;
  reason?: string;
}

export interface GoalLedger {
  items: GoalLedgerItem[];
  state: "draft" | "frozen";
  confirmed_by_user: boolean;
  pending_changes: (GoalLedgerPendingChange | unknown)[];
}

export interface GoalLastVerification {
  at: number | string | null;
  result: GoalVerificationResult | string;
  failures: (string | GoalVerificationFailure)[];
}

export function formatVerificationFailure(item: string | GoalVerificationFailure): string {
  if (typeof item === "string") return item;
  const prefix = item.req_id ? `${item.req_id} ` : "";
  return `${prefix}${item.code}${item.detail ? `: ${item.detail}` : ""}`;
}

export interface GoalUsageFinal {
  turns: number;
  active_seconds: number;
  tokens: number;
  tokens_total_incl_cache: number;
  auto_approvals: number;
  declines: number;
}

export interface ThreadGoal {
  objective: string;
  status: GoalStatus;
  cause: GoalPauseCause | null;
  wait: GoalWait | null;
  created_at: number;
  updated_at: number;
  turns: number;
  active_seconds: number;
  tokens: number;
  tokens_total_incl_cache: number;
  budget: GoalBudget;
  ledger: GoalLedger;
  last_verification: GoalLastVerification | null;
  auto_approvals: number;
  declines: number;
  agent_note: string | null;
  usage_final: GoalUsageFinal | null;
}

export interface GoalResponse {
  goal: ThreadGoal | null;
  available: boolean;
}

export const OPEN_GOAL_STATUSES = new Set<GoalStatus>([
  "active",
  "paused",
  "budget_paused",
  "waiting_user",
]);

export const TERMINAL_GOAL_STATUSES = new Set<GoalStatus>([
  "complete",
  "complete_with_gaps",
  "impossible",
  "ended",
]);

const url = (threadId: string) =>
  `${resolveBrowserApiBase() || "/api"}/threads/${encodeURIComponent(threadId)}/goal`;

async function requestPath(path: string, init?: RequestInit): Promise<GoalResponse> {
  const res = await fetch(path, { cache: "no-store", ...init });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(apiError(body, `HTTP ${res.status}`));
  return body as GoalResponse;
}

const request = (threadId: string, init?: RequestInit) => requestPath(url(threadId), init);

export interface GoalBudgetExtend {
  turns?: number;
  hours?: number;
  tokens?: number;
}

export const fetchGoal = (threadId: string) => request(threadId);

export const setGoalStatus = (threadId: string, status: "paused" | "active") =>
  request(threadId, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ status }),
  });

export interface GoalLedgerItemInput {
  id?: string;
  excerpt: string;
  check: GoalLedgerCheck;
  acceptance: string;
  source?: GoalLedgerSource;
}

export interface GoalLedgerPatch {
  confirmed?: boolean;
  items?: GoalLedgerItemInput[];
  dismiss_pending?: string[];
}

export const extendGoal = (threadId: string, extend: GoalBudgetExtend) =>
  request(threadId, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ status: "active", extend }),
  });

export const acceptGoalClosure = (threadId: string) =>
  request(threadId, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ accept_closure: true }),
  });

export const patchGoalLedger = (threadId: string, ledger: GoalLedgerPatch) =>
  request(threadId, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ledger }),
  });

export const endGoal = (threadId: string, cancelRuns: boolean): Promise<GoalResponse> =>
  requestPath(`${url(threadId)}/end`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ cancel_runs: cancelRuns }),
  });

export const deleteGoal = (threadId: string) => request(threadId, { method: "DELETE" });
