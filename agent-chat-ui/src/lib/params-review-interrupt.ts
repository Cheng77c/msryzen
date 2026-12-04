import { Interrupt } from "@langchain/langgraph-sdk";

export interface PermissionInfo {
  category?: string;
  /** Chinese backend wording — shown only in the Chinese interface, and only
   *  when there is no `code`. */
  reason?: string;
  tool?: string;
  /** Stable reason code; the card words it from `approval.reason.<code>`. */
  code?: string | null;
  args?: Record<string, string | number>;
}

export interface WorkflowEditOp {
  op: string;
  step_id?: string;
  tool?: string;
  from?: string;
  to?: string;
  changed?: string[];
  role?: string;
  source?: string;
  forked_from?: string;
  pinned?: string | null;
  map_over?: string | null;
  template_id?: string;
  name?: string;
  manifest_id?: string;
  version?: number | null;
  source_tab_id?: string;
  note?: string;
  warnings?: { code?: string; field?: string; message?: string; severity?: string }[];
}

export interface WorkflowEditSnapshot {
  steps?: string[];
  edges?: { from: string; to: string }[];
}

export interface WorkflowEditPreflightIssue {
  code?: string;
  field?: string;
  message?: string;
  severity?: string;
}

export interface WorkflowEditPreflight {
  valid?: boolean;
  errors?: (string | WorkflowEditPreflightIssue)[];
  warnings?: (string | WorkflowEditPreflightIssue)[];
  note?: string;
}

export interface WorkflowEditInfo {
  tab_id?: string | null;
  new_tab?: boolean;
  ops?: WorkflowEditOp[];
  before?: WorkflowEditSnapshot;
  after?: WorkflowEditSnapshot;
  preflight?: WorkflowEditPreflight;
  preset_issuance?: Record<string, unknown> | null;
}

export interface BashCommandItem {
  text: string;
  rule_id?: string;
  decision?: "allow" | "ask" | "deny" | string;
  justification?: string;
  read_only?: boolean;
  network?: boolean;
  redirects?: string[];
  grant?: string;
}

export interface BashApprovalInfo {
  parsed?: boolean;
  reason?: string;
  commands?: BashCommandItem[];
  grant?: string;
  choices?: string[];
}

/** One step in a runner approval (run_draft / run_dag). `node_id` for draft
 *  nodes, `id` (step_id) for ephemeral DAG steps — at least one is present. */
export interface RunnerStep {
  node_id?: string;
  id?: string;
  tool: string | null;
  display_params?: Record<string, unknown>;
  valid?: boolean;
  errors?: { field: string; message: string }[];
  /** A multi-graph start marks each flat step with its graph. */
  tab_id?: string;
}

/** What a run would wire on its own (design 3.7), as the backend's preflight reports it. */
export interface ExecutionPlan {
  requires_confirmation?: boolean;
  implicit_dependencies?: { from: string; to: string; wiring?: string; reason?: string }[];
}

interface RunnerInputGroup {
  paths: string[];
  count: number;
  locations?: { kind: "shared" | "unknown" | "local"; path: string }[];
}

export interface RunnerInputs {
  data: RunnerInputGroup;
  fasta: RunnerInputGroup;
  annotation: RunnerInputGroup;
}

/** One graph's plan on a multi-graph start card (`runner.plans[]`, P4-B3). */
export interface RunnerPlan {
  tab_id: string;
  title?: string | null;
  steps: RunnerStep[];
  execution_plan?: ExecutionPlan;
  semantic_warnings?: unknown[];
  inputs?: RunnerInputs | null;
}

/** Canonical payload shared by all runner approvals; `steps` is the standard,
 *  the rest is action-specific context (mode for run_draft, scope for run_dag). */
export interface RunnerInfo {
  steps: RunnerStep[];
  inputs?: RunnerInputs | null;
  /** Present on a multi-graph start; an older card has only the flat `steps`. */
  tab_ids?: string[];
  plans?: RunnerPlan[];
  node_id?: string;
  mode?: string;
  scope?: string;
  target_step_id?: string | null;
}

/** What a `register_toolpack` approval would make global. Structured fields
 *  only: every word on the card comes from the dictionary. */
export interface ToolpackRegistration {
  name: string;
  label?: string | null;
  version?: string | null;
  family?: string[];
  params_count: number;
  inputs: { role: string; extensions: string[] }[];
  outputs: string[];
  has_example: boolean;
  available: boolean;
  /** Whether the environment check could see the program that actually runs.
   *  Absent on an older backend, which means the answer was a checked one.
   *  `available: false` with `availability_verified: false` is "cannot tell",
   *  not "missing" — the card must not say the program was not found (D116). */
  availability_verified?: boolean;
  /** Why the check could not confirm, and how to fix the declaration. Shown
   *  only for the unverified state; a person approving that pack needs the
   *  fix, not an unexplained warning. */
  availability_reasons?: string[];
  /** The draft folder, relative to the thread's workspace. */
  path: string;
  /** Where the registration lands. Absent on an older backend: read as "global". */
  scope?: "global" | "session";
}

/** What a `run_workflow action=cancel` approval stops. */
export interface CancelTarget {
  target?: string | null;
  id?: string | null;
}

export interface ApprovalInterruptValue {
  approval_id: string;
  action: string;
  tool_names: string[];
  rationale: string;
  permission?: PermissionInfo;
  /** Call args for a permission approval — shown so the user can see what runs. */
  params?: Record<string, unknown>;
  runner?: RunnerInfo;
  toolpack?: ToolpackRegistration;
  cancel_target?: CancelTarget;
  workflow_edit?: WorkflowEditInfo;
  bash?: BashApprovalInfo;
}

export function isParamsReviewInterrupt(
  value: unknown,
): value is Interrupt<ApprovalInterruptValue> {
  const v = value as Interrupt<ApprovalInterruptValue> | undefined;
  if (!v || typeof v !== "object") return false;
  const iv = (v as { value?: unknown }).value as Partial<ApprovalInterruptValue> | undefined;
  if (!iv || typeof iv !== "object") return false;
  return (
    typeof iv.approval_id === "string" &&
    typeof iv.action === "string" &&
    Array.isArray(iv.tool_names)
  );
}
