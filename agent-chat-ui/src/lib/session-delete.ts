/**
 * 会话删除的接口层：删除预览、发起删除、删除进度，以及把后端的错误整理成界面能显示的结构。
 *
 * 契约见后端 `topdown_agent/api/thread_delete.py` 文件头。要点：
 * - 错误体一律 `{code, message, details}`（旧版曾写作 `error_code`，两个都认）；
 * - `POST .../delete` 最多等 2 秒：200 已删除；202 仍在后台（stopping / cleaning）；
 * - 后台阶段被拒时不会再有 409，只能从 `deletion-status` 读到 `refused`；
 * - 正在删除的会话不会出现在后端的会话搜索里，所以列表要自己保留这一行。
 *
 * 这里所有解析都容错：记录缺字段时丢掉该字段（或整条），不让会话列表因此渲染不出来。
 */
import { resolveBrowserApiBase } from "@/lib/backend-url";

export type DeletionStage = "stopping" | "cleaning" | "unknown";

export interface DeletionEntry {
  threadId: string;
  stage: DeletionStage;
  filesLeft: number;
  lastError: string | null;
}

export interface DeletionPreview {
  conversation: boolean;
  workflows: number;
  runs: number;
  nodes: number;
  autosearchRuns: number;
  dirs: Array<{ path: string; bytes: number }>;
  totalBytes: number;
  sharedFiles: Array<{ path: string; referencedBy: string[] }>;
  skippedPaths: Array<{ path: string; reason: string }>;
  blockers: DeleteFailure[];
}

/** 一次被后端拒绝的结果：`lines` 是原始信息逐条整理出来的文字，路径和数字原样保留。 */
export interface DeleteFailure {
  status: number;
  code: string;
  message: string;
  lines: string[];
}

export type DeleteOutcome =
  | { kind: "deleted"; refused: string[] }
  | { kind: "background"; stage: DeletionStage; filesLeft: number }
  | { kind: "failed"; failure: DeleteFailure };

export type DeletionStatus =
  | { state: "none" | "stopping" | "cleaning" | "deleted"; filesLeft: number; lastError: string | null; refused: string[] }
  | { state: "refused"; failure: DeleteFailure };

type Rec = Record<string, unknown>;
const isRec = (v: unknown): v is Rec => typeof v === "object" && v !== null && !Array.isArray(v);
const str = (v: unknown): string => (typeof v === "string" ? v : "");
const num = (v: unknown): number => (typeof v === "number" && Number.isFinite(v) && v >= 0 ? v : 0);

function base(): string {
  return resolveBrowserApiBase() || "/api";
}
const enc = encodeURIComponent;

async function readJson(res: Response): Promise<unknown> {
  try {
    return await res.json();
  } catch {
    return null;
  }
}

/** 后端 details 里的一项（对象或字符串）整理成一行文字；字段按「类别 · 编号 · 状态 · 路径 · 说明」取，有什么写什么。 */
export function detailLine(d: unknown): string {
  if (typeof d === "string") return d;
  if (!isRec(d)) return "";
  // 阻断项自带一句完整的 detail（已含路径与会话），再拼其它字段只会重复
  if (str(d.detail)) return str(d.detail);
  const sessions = Array.isArray(d.sessions) ? d.sessions.filter((s) => typeof s === "string").join("、") : "";
  const refs = Array.isArray(d.references) ? d.references.filter((s) => typeof s === "string").join("、") : "";
  return [str(d.path), str(d.id) || str(d.node_id), str(d.status), sessions, refs, str(d.message)]
    .filter(Boolean)
    .join(" · ");
}

export function failureFrom(status: number, body: unknown): DeleteFailure {
  const b = isRec(body) ? body : {};
  const details = Array.isArray(b.details) ? b.details : [];
  const message = str(b.message) || str(b.detail) || str(b.error);
  return {
    status,
    code: str(b.code) || str(b.error_code),
    message,
    lines: details.map(detailLine).filter(Boolean),
  };
}

function parsePreview(body: unknown): DeletionPreview {
  const b = isRec(body) ? body : {};
  const wd = isRec(b.will_delete) ? b.will_delete : {};
  const wk = isRec(b.will_keep) ? b.will_keep : {};
  const dirs: DeletionPreview["dirs"] = [];
  for (const key of ["output_dirs", "artifact_dirs", "autosearch_dirs", "uploads"]) {
    const arr = wd[key];
    if (!Array.isArray(arr)) continue;
    for (const d of arr) if (isRec(d) && str(d.path)) dirs.push({ path: str(d.path), bytes: num(d.bytes) });
  }
  const shared = Array.isArray(wk.shared_files) ? wk.shared_files : [];
  const skipped = Array.isArray(wk.skipped_paths) ? wk.skipped_paths : [];
  const blockers = Array.isArray(b.blockers) ? b.blockers : [];
  return {
    conversation: wd.conversation !== false,
    workflows: num(wd.workflows),
    runs: num(wd.runs),
    nodes: num(wd.nodes),
    autosearchRuns: num(wd.autosearch_runs),
    dirs,
    totalBytes: num(wd.total_bytes),
    sharedFiles: shared
      .filter((s): s is Rec => isRec(s) && !!str(s.path))
      .map((s) => ({
        path: str(s.path),
        referencedBy: Array.isArray(s.referenced_by) ? s.referenced_by.filter((x): x is string => typeof x === "string") : [],
      })),
    skippedPaths: skipped.filter((s): s is Rec => isRec(s) && !!str(s.path)).map((s) => ({ path: str(s.path), reason: str(s.reason) })),
    blockers: blockers.filter(isRec).map((x) => ({
      status: 409,
      code: str(x.code) || "CROSS_SESSION_REFERENCE",
      message: str(x.detail) || str(x.message),
      lines: [detailLine(x)].filter(Boolean),
    })),
  };
}

/** 删除预览。非 2xx 抛 `DeleteFailureError`（410 / 404 / 400 都在里面）。 */
export async function fetchDeletionPreview(threadId: string): Promise<DeletionPreview> {
  const res = await fetch(`${base()}/threads/${enc(threadId)}/deletion-preview`);
  const body = await readJson(res);
  if (!res.ok) throw new DeleteFailureError(failureFrom(res.status, body));
  return parsePreview(body);
}

export class DeleteFailureError extends Error {
  constructor(readonly failure: DeleteFailure) {
    super(failure.message || failure.code || `HTTP ${failure.status}`);
  }
}

function stageOf(v: unknown): DeletionStage {
  return v === "stopping" ? "stopping" : v === "db_deleted" || v === "cleaning" ? "cleaning" : "unknown";
}

function refusedPaths(v: unknown): string[] {
  return Array.isArray(v)
    ? v.filter(isRec).map((r) => [str(r.path), str(r.reason)].filter(Boolean).join(" · ")).filter(Boolean)
    : [];
}

export async function requestDelete(threadId: string): Promise<DeleteOutcome> {
  const res = await fetch(`${base()}/threads/${enc(threadId)}/delete`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ confirmed: true }),
  });
  const body = await readJson(res);
  if (res.status === 200) return { kind: "deleted", refused: refusedPaths(isRec(body) ? body.refused : null) };
  if (res.status === 202) {
    const b = isRec(body) ? body : {};
    return {
      kind: "background",
      stage: b.status === "stopping" ? "stopping" : "cleaning",
      filesLeft: num(b.files_left),
    };
  }
  return { kind: "failed", failure: failureFrom(res.status, body) };
}

/** 正在删除的会话；记录缺 thread_id 的整条丢弃，其余字段缺了就取默认值。取不到时返回 null（不是空表）。 */
export async function fetchDeletions(): Promise<DeletionEntry[] | null> {
  try {
    const res = await fetch(`${base()}/threads/deletions`);
    if (!res.ok) return null;
    const body = await readJson(res);
    const arr = isRec(body) && Array.isArray(body.deletions) ? body.deletions : [];
    return arr
      .filter((d): d is Rec => isRec(d) && !!str(d.thread_id))
      .map((d) => ({
        threadId: str(d.thread_id),
        stage: stageOf(d.stage),
        filesLeft: num(d.files_left),
        lastError: str(d.last_error) || null,
      }));
  } catch {
    return null;
  }
}

/** 单个会话的删除进度；请求本身失败返回 null。 */
export async function fetchDeletionStatus(threadId: string): Promise<DeletionStatus | null> {
  try {
    const res = await fetch(`${base()}/threads/${enc(threadId)}/deletion-status`);
    const body = await readJson(res);
    if (!res.ok || !isRec(body)) return null;
    if (body.state === "refused") return { state: "refused", failure: failureFrom(409, body) };
    const state = body.state;
    if (state !== "none" && state !== "stopping" && state !== "cleaning" && state !== "deleted") return null;
    return {
      state,
      filesLeft: num(body.files_left),
      lastError: str(body.last_error) || null,
      refused: refusedPaths(body.refused),
    };
  } catch {
    return null;
  }
}

/** 后端判定「这个会话已被删除」的应答：410，或 409 且码为 THREAD_DELETED / THREAD_DELETING。 */
export function isThreadGoneResponse(status: number, body: unknown): boolean {
  if (status === 410) return true;
  if (status !== 409 || !isRec(body)) return false;
  const code = str(body.code) || str(body.error_code);
  return code === "THREAD_DELETED" || code === "THREAD_DELETING";
}

/** 其中「确认已经删完」的那部分：410，或码为 THREAD_DELETED（THREAD_DELETING 只是正在删，还可能被拒）。 */
export function isThreadDeletedResponse(status: number, body: unknown): boolean {
  if (status === 410) return true;
  if (status !== 409 || !isRec(body)) return false;
  return (str(body.code) || str(body.error_code)) === "THREAD_DELETED";
}

export function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let v = n / 1024;
  let i = 0;
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024;
    i++;
  }
  return `${v.toFixed(v >= 100 ? 0 : 1)} ${units[i]}`;
}
