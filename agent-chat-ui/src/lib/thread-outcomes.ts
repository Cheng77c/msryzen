/**
 * 空工作台的成果入口（设计稿 tab-session-naming-a §3）：会话里没有任何含步骤的流程、
 * 工作却在工作台之外完成时（AutoSearch、脚本），列出本会话的 AutoSearch 运行与已登记产物。
 * 数据来自 `GET /api/autosearch?thread_id=` 与 `GET /thread-outputs?thread_id=`；字段缺失时按没有处理。
 */
import { resolveBrowserApiBase } from "@/lib/backend-url";
import { hasRunWord, zhRunT, type RunT } from "@/i18n/run-wording";
import { clockOf } from "@/lib/run-summary";
import { listSweeps } from "@/lib/sweep-api";
import type { SweepRun } from "@/lib/sweep-types";

export interface OutputItem {
  title: string;
  type: string;
  path: string;
  version: number;
  updated_at: string | null;
}

export interface ThreadOutcomes {
  sweeps: SweepRun[];
  outputs: OutputItem[];
}

export const NO_OUTCOMES: ThreadOutcomes = { sweeps: [], outputs: [] };

/** 产物最多取 20 项（后端也这样限）。 */
export const OUTPUT_CAP = 20;

/** 接口返回的 JSON → 产物清单；接受 `[...]` 或 `{outputs|items|artifacts: [...]}`，丢掉没有标题也没有路径的项。 */
export function normalizeOutputs(raw: unknown): OutputItem[] {
  const list = Array.isArray(raw)
    ? raw
    : raw && typeof raw === "object"
      ? ((raw as Record<string, unknown>).outputs ??
        (raw as Record<string, unknown>).items ??
        (raw as Record<string, unknown>).artifacts)
      : null;
  if (!Array.isArray(list)) return [];
  const out: OutputItem[] = [];
  for (const x of list) {
    if (!x || typeof x !== "object") continue;
    const r = x as Record<string, unknown>;
    const path = typeof r.path === "string" ? r.path : "";
    const title = typeof r.title === "string" && r.title ? r.title : path.split(/[\\/]/).pop() ?? "";
    if (!title) continue;
    out.push({
      title,
      type: typeof r.type === "string" ? r.type : "",
      path,
      version: typeof r.version === "number" ? r.version : 0,
      updated_at: typeof r.updated_at === "string" ? r.updated_at : null,
    });
    if (out.length >= OUTPUT_CAP) break;
  }
  return out;
}

const newest = (a: string | null | undefined, b: string | null | undefined) =>
  (Date.parse(b ?? "") || 0) - (Date.parse(a ?? "") || 0);

/** 最近一次 AutoSearch 运行（按结束或创建时间）。 */
export function latestSweep(sweeps: readonly SweepRun[]): SweepRun | null {
  return [...sweeps].sort((a, b) => newest(a.finished_at ?? a.created_at, b.finished_at ?? b.created_at))[0] ?? null;
}

/** 最近更新的产物（按更新时间；缺时间的排后面）。 */
export function latestOutput(outputs: readonly OutputItem[]): OutputItem | null {
  return [...outputs].sort((a, b) => newest(a.updated_at, b.updated_at))[0] ?? null;
}

/** `已完成 · 14:12`；缺哪一项就不写哪一项，不认识的状态不写状态词。 */
export function sweepRecency(s: SweepRun, t: RunT = zhRunT): string {
  const key = `run.sweep.${s.state}`;
  const word = hasRunWord(key) ? t(key) : "";
  const clock = clockOf(s.finished_at ?? s.started_at ?? s.created_at);
  return [word, clock].filter(Boolean).join(" · ");
}

/**
 * 空状态是否换成成果入口：所有流程都没有步骤（包括只有本地占位的 Untitled-1），
 * 并且 AutoSearch 与产物至少一项非空。两项都为空时保持原样。
 */
export function showOutcomes(
  tabs: ReadonlyArray<{ steps?: readonly unknown[] | null }>,
  outcomes: ThreadOutcomes,
): boolean {
  if (tabs.some((t) => (t.steps ?? []).length > 0)) return false;
  return outcomes.sweeps.length > 0 || outcomes.outputs.length > 0;
}

/** 取本会话的成果；任一接口失败按该项为空处理（不挡住工作台）。 */
export async function fetchThreadOutcomes(threadId: string, signal?: AbortSignal): Promise<ThreadOutcomes> {
  const base = resolveBrowserApiBase() || "/api";
  const [sweeps, outputs] = await Promise.all([
    listSweeps(undefined, threadId).catch(() => [] as SweepRun[]),
    fetch(`${base}/thread-outputs?thread_id=${encodeURIComponent(threadId)}`, { cache: "no-store", signal })
      .then((r) => (r.ok ? r.json() : null))
      .then(normalizeOutputs)
      .catch(() => [] as OutputItem[]),
  ]);
  return { sweeps: Array.isArray(sweeps) ? sweeps.filter((sweep) => sweep.thread_id === threadId) : [], outputs };
}
