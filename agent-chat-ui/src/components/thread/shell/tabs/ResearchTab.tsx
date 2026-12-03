"use client";

import { SweepsPanel } from "../../sweeps-panel";
import type { DockTabProps } from "../dock-types";

/** 适配器：`DockTabProps` → 自动研究面板自己的 props。 */
export function ResearchTab({
  threadId,
  workspace,
  params,
  setParams,
  closeDock,
}: DockTabProps) {
  return (
    <SweepsPanel
      onClose={() => {
        setParams({ run: null });
        closeDock();
      }}
      workspacePath={workspace}
      threadId={threadId}
      initialRunId={params.run ?? null}
    />
  );
}
