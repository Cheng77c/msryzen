/**
 * 工作区坞（Dock）的宿主接口。设计稿 `docs/design/m10-frontend-shell.md` §2.2。
 *
 * 宿主只认这三个类型与一张登记表（`dock-registry.ts`）：新增一个标签页 =
 * 加一条登记记录 + 一个组件，宿主一行不用改。
 */
import type { Message } from "@langchain/langgraph-sdk";
import type { TranslationKey } from "@/i18n";
import type { LucideIcon } from "lucide-react";

import type { PipelineTree } from "@/hooks/useTreePoller";
import type { JobsKey } from "@/i18n/jobs";
import type { M10bKey } from "@/i18n/m10b";
import type { FocusJob } from "@/lib/thread-activity";
import type { ThreadDigest } from "@/lib/thread-digest";

export type DockTabId =
  | "workbench"
  | "files"
  | "artifacts"
  | "research"
  | "terminal"
  | "plan"
  | "jobs";

/** URL 里承载「坞开着并停在哪个标签」的查询参数名。无此参数即坞已关闭。 */
export const DOCK_QUERY_KEY = "ws";

/**
 * 标签内深链参数的完整清单，形如 `ws.<标签 id>.<名字>`。
 *
 * nuqs 的 `useQueryStates` 要求键在编译期已知，所以这里是唯一真源：新增一个
 * 深链参数必须在此登记，否则 `setParams` 写不进 URL。
 */
export const DOCK_PARAM_KEYS = [
  "ws.research.run",
  "ws.files.path",
  "ws.terminal.session",
  "ws.jobs.job",
] as const;
export type DockParamKey = (typeof DOCK_PARAM_KEYS)[number];

export interface DockTabContext {
  threadId: string | null;
  /** 线程工作区，未选为 null。 */
  workspace: string | null;
  /** 只读，用于派生角标 / 可见性。 */
  messages: Message[];
  /** 后端聚合摘要（开关关或未就绪为 null / 缺省）：`messages` 此时可能只是尾部。 */
  digest?: ThreadDigest | null;
  trees: PipelineTree[];
  /** 运行中的节点数（工作台角标）。 */
  runningCount: number;
  /** 运行中的自动研究运行数（自动研究角标）。 */
  runningSweepCount: number;
  /** 未完成的计划项数（计划角标）。`update_plan` 没被调用过就是 0。 */
  outstandingPlanCount: number;
  /** Background jobs on the current conversation (tab hidden when empty). */
  focusJobs?: FocusJob[];
}

export interface DockTabProps {
  threadId: string | null;
  workspace: string | null;
  /** 本标签是否可见。保活的标签在隐藏时必须自行暂停轮询。 */
  active: boolean;
  /** 标签内深链参数，落在 URL query。键已去掉 `ws.<标签 id>.` 前缀。 */
  params: Record<string, string>;
  setParams: (next: Record<string, string | null>) => void;
  /** 让自己成为激活标签（例如产物卡片被点开）。 */
  requestFocus: () => void;
  /** 把一段文本塞进聊天输入框（文件标签页「在对话中引用」用）。 */
  insertIntoComposer: (text: string) => void;
  /** 关闭整个坞。 */
  closeDock: () => void;
  /** 切到另一个标签（可带该标签的深链参数），例如工作台的成果入口跳到自动研究或产物。 */
  openTab?: (id: DockTabId, params?: Record<string, string | null>) => void;
}

export interface DockTabDef {
  id: DockTabId;
  /**
   * 词典键；标签条渲染时才翻译。
   *
   * 两种键并存是过渡态：主词典（`TranslationKey`）与本轨道暂存的
   * `M10bKey`。理由见 `i18n/m10b.ts` 的文件头——集成时把新键折进主词典，
   * 这里的联合类型随之收回成 `TranslationKey`。
   */
  labelKey: TranslationKey | M10bKey | JobsKey;
  icon: LucideIcon;
  order: number;
  /** 不满足则整条标签不出现在标签条上。 */
  visible: (ctx: DockTabContext) => boolean;
  /** 需要线程已选工作区；未选时标签可见但主体渲染 WorkspaceGate。 */
  requiresWorkspace: boolean;
  /** 生命周期：首次激活才挂载；keep=挂载后一直保活，drop=切走即卸载。 */
  lifecycle: "keep" | "drop";
  /** 标签右上角角标，null 不显示。 */
  badge?: (ctx: DockTabContext) => number | null;
  component: React.ComponentType<DockTabProps>;
  /** 保活标签由隐藏转可见时调用，用于重新测量 / fit 画布。 */
  onBecameVisible?: "remeasure" | null;
}
