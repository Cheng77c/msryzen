"use client";

import dynamic from "next/dynamic";

import type { DockTabProps } from "../dock-types";

// 工作台静态引入 @antv/x6（约 15MB JS）。动态导入让这坨包留在初始路由之外，
// 只有坞第一次激活工作台标签时才下载。
const WorkbenchPanel = dynamic(
  () =>
    import("../../panels/workbench/WorkbenchPanel").then(
      (m) => m.WorkbenchPanel,
    ),
  { ssr: false },
);

/** 适配器：`DockTabProps` → 工作台自己的 props。 */
export function WorkbenchTab({ threadId, closeDock, openTab }: DockTabProps) {
  return <WorkbenchPanel threadId={threadId ?? undefined} onClose={closeDock} onOpenDock={openTab} />;
}
