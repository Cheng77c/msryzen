// The notices and the extra list of the tool page (P2-E E3): why the settings file or a
// config file is not in force, that the machine scan is still going, and the programs
// found that the product cannot run yet.
"use client";

import React from "react";

import { useToolSupplyT } from "@/i18n/tool-supply";
import type { ConfigWarning } from "@/lib/tool-registry/registry";
import type { DetectOnly } from "@/lib/tool-registry/supply";

const NOTICE =
  "rounded-lg border border-warning/30 bg-warning/10 px-3 py-2 text-[13px] text-warning";

export function ToolSupplyNotices({
  warnings, configWarnings, scanUnfinished, scanFailed = false, readOnly = false,
}: {
  warnings: readonly string[];
  configWarnings: readonly ConfigWarning[];
  scanUnfinished: boolean;
  scanFailed?: boolean;
  /** 公开演示部署：设置只读，提示里不叫用户去点按钮。 */
  readOnly?: boolean;
}) {
  const ts = useToolSupplyT();
  if (warnings.length === 0 && configWarnings.length === 0 && !scanUnfinished && !scanFailed && !readOnly) return null;
  return (
    <div className="flex flex-col gap-2">
      {warnings.length > 0 && (
        <div role="alert" data-testid="supply-warnings" className={NOTICE}>
          {warnings.map((w) => <div key={w}>{w}</div>)}
        </div>
      )}
      {configWarnings.length > 0 && (
        <div role="alert" data-testid="supply-config-warnings" className={NOTICE}>
          {configWarnings.map((w) => <div key={w.file + w.message}>{w.text}</div>)}
        </div>
      )}
      {readOnly && (
        <div role="status" data-testid="supply-read-only" className="rounded-lg border border-line bg-muted px-3 py-2 text-[13px] text-fg-muted">
          {ts("supply.readOnly")}
        </div>
      )}
      {scanFailed && (
        <div role="status" data-testid="supply-scan-failed" className={NOTICE}>
          {ts(readOnly ? "supply.scan.failedReadOnly" : "supply.scan.failed")}
        </div>
      )}
      {scanUnfinished && (
        <div role="status" data-testid="supply-scan-unfinished" className={NOTICE}>
          {ts("supply.scan.unfinished")}
        </div>
      )}
    </div>
  );
}

export function DetectOnlyList({ items }: { items: readonly DetectOnly[] }) {
  const ts = useToolSupplyT();
  if (items.length === 0) return null;
  return (
    <section data-testid="supply-detect-only" className="rounded-xl border border-line bg-card px-3 py-2">
      <h3 className="text-[13px] font-medium text-foreground">{ts("supply.detectOnly.title")}</h3>
      <p className="mt-0.5 text-[12px] text-fg-subtle">{ts("supply.detectOnly.hint")}</p>
      <ul className="mt-2 flex flex-col gap-1 text-[13px]">
        {items.map((d) => (
          <li key={d.tool + d.path} className="flex flex-wrap items-baseline gap-x-2">
            <span className="font-medium">{d.label}</span>
            <span className="rounded-full bg-muted px-2 py-0.5 text-[12px] text-fg-muted">
              {ts("supply.status.detectOnly")}
            </span>
            {d.version && <span className="font-mono text-[12px] text-fg-muted">{d.version}</span>}
            <span className="font-mono text-[12px] break-all text-fg-subtle" title={d.path}>{d.path}</span>
          </li>
        ))}
      </ul>
    </section>
  );
}
