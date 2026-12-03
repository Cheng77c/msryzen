// LogsSection — the tail of this step's last run (design §12.1).
//
// The incremental poll, its byte offsets and its stop-on-terminal-status all
// live in the bottom-up panel's LogView, which this reuses as-is. Only the
// "nothing yet" case is its own: LogView's wording names that panel's own
// Run button, which does not exist here.
"use client";

import React from "react";

import { useT } from "@/i18n";
import { LogView } from "../../bottom-up/plugins/inspectorTabs";

export function LogsSection({
  nodeId,
  tool,
}: {
  nodeId: string | null;
  tool: string;
}) {
  const t = useT();
  return (
    <section className="nd-sec" data-testid="logs-section">
      <h4 className="nd-sec__title">{t("workbench.tab.logs")}</h4>
      {nodeId ? (
        <LogView nodeId={nodeId} tool={tool} />
      ) : (
        <div className="nd-empty" data-testid="logs-empty">
          {t("workbench.logs.empty")}
        </div>
      )}
    </section>
  );
}
