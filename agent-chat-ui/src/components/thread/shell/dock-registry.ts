/**
 * 工作区坞的标签登记表 —— 设计稿 §2.2 的唯一真源。
 *
 * 新增一个标签页 = 在这里加一条记录 + 写一个吃 `DockTabProps` 的组件。
 * `WorkspaceDock` / `DockTabStrip` 都只读这张表，宿主不认识任何具体面板。
 */
import { Activity, Beaker, FileText, FolderTree, GitGraph, ListChecks, SquareTerminal } from "lucide-react";

import {
  artifactsWithDigest,
  hasPlanResultWithDigest,
  hasTerminalWithDigest,
} from "@/lib/thread-digest";

import { JobsTab } from "../jobs-panel/JobsTab";
import { ArtifactsTab } from "./tabs/ArtifactsTab";
import { FilesTab } from "./tabs/FilesTab";
import { PlanTab } from "./tabs/PlanTab";
import { ResearchTab } from "./tabs/ResearchTab";
import { TerminalTab } from "./tabs/TerminalTab";
import { WorkbenchTab } from "./tabs/WorkbenchTab";
import type { DockTabDef, DockTabId } from "./dock-types";

/**
 * 顺序即标签条顺序（设计稿 §2.3）。终端（M4）与计划（M2）是 m10-b 追加的两条。
 *
 * 这两条的 `visible` 不是恒真：设计稿 §2.3 写「对应能力未上线前返回 false」，
 * 而两者的能力都已上线，于是改成**有内容才出现**——一次对话里没开过终端、没列
 * 过计划时，标签条上凭空多两个永远空着的标签只会让人以为坏了。
 */
export const DOCK_TABS: DockTabDef[] = [
  {
    id: "workbench",
    labelKey: "dock.tab.workbench",
    icon: GitGraph,
    order: 1,
    visible: () => true,
    requiresWorkspace: true,
    // 保活：工作台持有 X6 实例、图文档同步循环与画布视口 / 选中态，
    // 每次切走重挂会让用户丢掉缩放与选中。
    lifecycle: "keep",
    badge: (ctx) => (ctx.runningCount > 0 ? ctx.runningCount : null),
    component: WorkbenchTab,
    onBecameVisible: "remeasure",
  },
  {
    id: "files",
    labelKey: "dock.tab.files",
    icon: FolderTree,
    order: 2,
    visible: () => true,
    requiresWorkspace: true,
    lifecycle: "keep",
    component: FilesTab,
  },
  {
    id: "artifacts",
    labelKey: "dock.tab.artifacts",
    icon: FileText,
    order: 3,
    visible: () => true,
    requiresWorkspace: false,
    lifecycle: "keep",
    badge: (ctx) => {
      const count = artifactsWithDigest(ctx.digest ?? null, ctx.messages).length;
      return count > 0 ? count : null;
    },
    component: ArtifactsTab,
  },
  {
    id: "research",
    labelKey: "dock.tab.research",
    icon: Beaker,
    order: 4,
    visible: () => true,
    requiresWorkspace: true,
    lifecycle: "keep",
    badge: (ctx) =>
      ctx.runningSweepCount > 0 ? ctx.runningSweepCount : null,
    component: ResearchTab,
  },
  {
    id: "terminal",
    labelKey: "dock.tab.terminal",
    icon: SquareTerminal,
    order: 5,
    // agent 在本线程开过会话才出现。判据与标签页自己的数据源同一个：消息流。
    visible: (ctx) => hasTerminalWithDigest(ctx.digest ?? null, ctx.messages),
    requiresWorkspace: true,
    // 强制保活：PTY 会话不能随标签切换死掉（设计稿 §2.3）。前端这一份是只读
    // 视图，保活保的是滚动位置与搜索状态；会话本身在后端进程里。
    lifecycle: "keep",
    component: TerminalTab,
  },
  {
    id: "plan",
    labelKey: "dock.tab.plan",
    icon: ListChecks,
    order: 6,
    visible: (ctx) =>
      ctx.outstandingPlanCount > 0 ||
      hasPlanResultWithDigest(ctx.digest ?? null, ctx.messages),
    requiresWorkspace: false,
    lifecycle: "keep",
    badge: (ctx) =>
      ctx.outstandingPlanCount > 0 ? ctx.outstandingPlanCount : null,
    component: PlanTab,
  },
  {
    id: "jobs",
    labelKey: "dock.tab.jobs",
    icon: Activity,
    order: 7,
    visible: (ctx) => (ctx.focusJobs?.length ?? 0) > 0,
    requiresWorkspace: false,
    lifecycle: "keep",
    badge: (ctx) => {
      const running = (ctx.focusJobs ?? []).filter((j) => j.state === "RUNNING").length;
      return running > 0 ? running : null;
    },
    component: JobsTab,
  },
];

/** 坞默认激活的标签（设计稿待拍板 1：默认「工作台」，坞默认关闭）。 */
export const DEFAULT_DOCK_TAB: DockTabId = "workbench";

export function findDockTab(id: string | null): DockTabDef | undefined {
  return DOCK_TABS.find((tab) => tab.id === id);
}
