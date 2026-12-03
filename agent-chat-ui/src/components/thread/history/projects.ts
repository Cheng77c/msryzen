// 侧栏按项目（工作区）分组对话的纯逻辑：分组、排序、同名消歧、折叠状态。
import type { Thread } from "@langchain/langgraph-sdk";

import { readSystemEvent } from "@/lib/background-tasks";
import { DO_NOT_RENDER_ID_PREFIX, hasPlatformContext } from "@/lib/message-visibility";
import { getContentString } from "../utils";
import { getTitleOverride, pickTitle, readStoredTitle } from "@/lib/session-title";

export interface ProjectGroup {
  /** 工作区绝对路径；默认项目为 null */
  path: string | null;
  /** 显示名：文件夹名；默认项目为空串（由界面提供名称） */
  name: string;
  /** 另有同名项目时附上的父目录名，用来区分；否则为空串 */
  hint: string;
  threads: Thread[];
}

/** 对话所属的工作区路径（后端 thread-list 附带的 `workspace` 字段）。 */
export function threadWorkspace(t: Thread): string | null {
  const ws = (t as unknown as { workspace?: unknown }).workspace;
  return typeof ws === "string" && ws ? ws : null;
}

/** 示例卡为每次运行复制出来的隔离工作区（`.studio-demo-workspaces/<thread_id>`）。
 *  文件夹名是随机 id，不是用户选的项目，侧栏不按它分组。 */
export function isDemoWorkspace(path: string): boolean {
  return segments(path).includes(".studio-demo-workspaces");
}

/** 第一条用户可见消息的文字；自动续跑、运行结束通知这类隐藏消息不算。没有消息为空串。 */
export function threadFirstText(t: Thread): string {
  if (
    typeof t.values === "object" &&
    t.values &&
    "messages" in t.values &&
    Array.isArray(t.values.messages) &&
    t.values.messages?.length > 0
  ) {
    const firstMessage = t.values.messages.find(
      (m: {
        id?: string;
        type?: string;
        additional_kwargs?: Record<string, unknown>;
      }) =>
        !m.id?.startsWith(DO_NOT_RENDER_ID_PREFIX) &&
        !m.additional_kwargs?.skill_invocation &&
        readSystemEvent(m) === null &&
        !hasPlatformContext(m),
    );
    if (firstMessage) {
      const displayText = firstMessage.additional_kwargs?.display_text;
      if (typeof displayText === "string") return displayText;
      return getContentString(firstMessage.content);
    }
  }
  return "";
}

/**
 * 对话在列表里的标题，与对话区顶部、浏览器标签页、通知同源：user > model > 首行前 60 个字。
 * 改名 / 重新生成的结果（共享表）优先于线程元数据里存的标题。
 */
export function threadTitle(t: Thread): string {
  const override = getTitleOverride(t.thread_id);
  const stored = [
    override === undefined ? (readStoredTitle(t.metadata) ?? readStoredTitle(t)) : override,
  ];
  const picked = pickTitle(stored, threadFirstText(t));
  return picked || t.thread_id;
}

/** User-visible thread title, falling back to `untitledLabel` when untitled. */
export function displayThreadTitle(t: Thread, untitledLabel: string): string {
  const title = threadTitle(t);
  return title && title !== t.thread_id ? title : untitledLabel;
}

// Windows 路径用反斜杠：两种分隔符都认
const segments = (path: string) => path.split(/[\\/]/).filter(Boolean);

export function projectName(path: string): string {
  return segments(path).pop() ?? path;
}

/** User-visible project label that hides `.studio-demo-workspaces/<uuid>`. */
export function displayProjectName(path: string, personalWorkspaceLabel: string): string {
  return isDemoWorkspace(path) ? personalWorkspaceLabel : projectName(path);
}

/**
 * 每个路径的消歧提示：文件夹名与别的路径重名时取父目录名（父目录也重名就再往上一级拼），
 * 不重名为空串。
 */
export function projectHints(paths: string[]): Map<string, string> {
  const hints = new Map<string, string>();
  const byName = new Map<string, string[]>();
  for (const p of new Set(paths)) {
    const n = projectName(p);
    byName.set(n, [...(byName.get(n) ?? []), p]);
  }
  for (const [, same] of byName) {
    if (same.length < 2) {
      hints.set(same[0], "");
      continue;
    }
    const parents = same.map((p) => segments(p).slice(0, -1));
    const depth = Math.max(...parents.map((s) => s.length));
    for (let k = 1; k <= Math.max(depth, 1); k++) {
      const tails = parents.map((s) => s.slice(-k).join("/"));
      if (new Set(tails).size === tails.length || k >= depth) {
        same.forEach((p, i) => hints.set(p, tails[i]));
        break;
      }
    }
  }
  return hints;
}

function stamp(t: Thread): number {
  const v = Date.parse(String(t.updated_at ?? t.created_at ?? ""));
  return Number.isFinite(v) ? v : 0;
}

/** 登记过的项目（侧栏「添加项目」），后端 GET /projects 的一行。 */
export interface RegisteredProject {
  path: string;
  added_at: string;
}

/**
 * 按工作区分组：项目按最近活动从新到旧（最近的对话，登记过的项目也算登记时间），
 * 组内对话按时间从新到旧；示例和没有工作区的对话进末尾的「默认项目」。时间相同或缺失时保持原顺序。
 * `registered` 里还没有对话的项目作为空组出现——刚添加的因此排在最前。
 */
export function groupThreadsByProject(
  threads: Thread[],
  registered: RegisteredProject[] = [],
): ProjectGroup[] {
  const byPath = new Map<string, Thread[]>();
  const defaults: Thread[] = [];
  for (const t of threads) {
    const ws = threadWorkspace(t);
    if (!ws || isDemoWorkspace(ws)) defaults.push(t);
    else byPath.set(ws, [...(byPath.get(ws) ?? []), t]);
  }
  const addedAt = new Map(registered.map((p) => [p.path, Date.parse(p.added_at) || 0]));
  const empty = [...addedAt.keys()].filter((p) => !byPath.has(p));
  const sortNewest = (list: Thread[]) => [...list].sort((a, b) => stamp(b) - stamp(a));
  const hints = projectHints([...byPath.keys(), ...empty]);
  const groups: ProjectGroup[] = [...byPath.entries()].map(([path, list]) => ({
    path,
    name: projectName(path),
    hint: hints.get(path) ?? "",
    threads: sortNewest(list),
  }));
  for (const path of empty) {
    groups.push({ path, name: projectName(path), hint: hints.get(path) ?? "", threads: [] });
  }
  const activity = (g: ProjectGroup) =>
    Math.max(g.threads.length ? stamp(g.threads[0]) : 0, g.path ? addedAt.get(g.path) ?? 0 : 0);
  groups.sort((a, b) => activity(b) - activity(a));
  if (defaults.length) groups.push({ path: null, name: "", hint: "", threads: sortNewest(defaults) });
  return groups;
}

/** 默认项目沿用原来无项目分组的折叠键（路径不会取这个值）。 */
export const UNGROUPED_KEY = "\u0000ungrouped";

export const groupKey = (g: Pick<ProjectGroup, "path">) => g.path ?? UNGROUPED_KEY;

const COLLAPSED_KEY = "td.collapsedProjects";

export function loadCollapsed(): Set<string> {
  try {
    const raw = window.localStorage.getItem(COLLAPSED_KEY);
    const parsed: unknown = raw ? JSON.parse(raw) : [];
    return new Set(Array.isArray(parsed) ? parsed.filter((x): x is string => typeof x === "string") : []);
  } catch {
    return new Set();
  }
}

export function saveCollapsed(keys: Set<string>): void {
  try {
    window.localStorage.setItem(COLLAPSED_KEY, JSON.stringify([...keys]));
  } catch {
    // 记不住就只在本次会话生效
  }
}

/**
 * 首页项目下拉的候选：侧栏里已有的项目（按最近活动），再补上不在其中的额外路径
 * （本对话当前的工作区、上次选过的文件夹）；同名的附父目录名。
 */
export function projectChoices(
  threads: Thread[],
  extra: Array<string | null>,
): Array<{ path: string; name: string; hint: string }> {
  const paths = groupThreadsByProject(threads).flatMap((g) => (g.path ? [g.path] : []));
  for (const p of extra) if (p && !paths.includes(p)) paths.push(p);
  const hints = projectHints(paths);
  return paths.map((path) => ({ path, name: projectName(path), hint: hints.get(path) ?? "" }));
}
