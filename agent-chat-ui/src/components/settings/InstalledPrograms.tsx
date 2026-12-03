// 设置 → 已装工具（设计稿 §5、§5.1）。列出本机找到的质谱软件与全部确认记录，
// 在这里确认或撤销。这是确认记录**唯一**的写入口：对话里的 agent 没有对应的工具。
//
// 页上写明两件事，措辞按设计稿 §1：确认之后程序以当前用户的全部权限运行；确认
// 记录挡不住已经获准运行的代码。不写成「agent 改不了」。
"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { useToolTrustT, type ToolTrustKey } from "@/i18n/tool-trust";
import {
  confirmProgram,
  fetchPrograms,
  revokeProgram,
  type ProgramState,
  type ProgramsResponse,
} from "@/lib/tool-trust/api";
import { cn } from "@/lib/utils";

import { EmptyState, SettingsPageFrame, StatusPill, type SettingsStatusTone } from "./shared";

const CELL = "border-b border-line px-3 py-2 align-top";

const STATE: Record<ProgramState, { key: ToolTrustKey; tone: SettingsStatusTone }> = {
  confirmed: { key: "trust.state.confirmed", tone: "ok" },
  stale: { key: "trust.state.stale", tone: "warn" },
  revoked: { key: "trust.state.revoked", tone: "off" },
  unconfirmed: { key: "trust.state.unconfirmed", tone: "off" },
  missing: { key: "trust.state.missing", tone: "error" },
};

const COLUMNS: ToolTrustKey[] = [
  "trust.column.program",
  "trust.column.version",
  "trust.column.foundBy",
  "trust.column.status",
  "trust.column.actions",
];

type Row = {
  path: string;
  label: string;
  version: string | null;
  foundBy: ToolTrustKey;
  state: ProgramState;
};

/** One row per program path: what discovery found, then any record it did not
 *  find (a program confirmed by hand, or one that has since moved away). */
function rowsOf(data: ProgramsResponse): Row[] {
  const rows = new Map<string, Row>();
  for (const c of data.candidates) {
    rows.set(c.path, {
      path: c.path,
      label: c.label,
      version: c.version,
      foundBy: `trust.foundBy.${c.found_by}` as ToolTrustKey,
      state: c.state,
    });
  }
  for (const r of data.records) {
    if (rows.has(r.path)) continue;
    rows.set(r.path, {
      path: r.path,
      label: r.label ?? r.path.split(/[\\/]/).pop() ?? r.path,
      version: null,
      foundBy: "trust.foundBy.record",
      state: r.state,
    });
  }
  return [...rows.values()];
}

const NOT_APPLIED_KEY: Record<"sandbox" | "desktop", ToolTrustKey> = {
  sandbox: "trust.notApplied",
  desktop: "trust.notAppliedDesktop",
};

const errorText = (e: unknown) => (e instanceof Error ? e.message : String(e));

export function InstalledPrograms() {
  const t = useToolTrustT();
  const [data, setData] = useState<ProgramsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      setData(await fetchPrograms());
      setError(null);
    } catch (e) {
      setError(errorText(e));
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const rows = useMemo(() => (data ? rowsOf(data) : []), [data]);
  const confirmed = rows.filter((r) => r.state === "confirmed").length;
  const notAppliedKey: ToolTrustKey = data?.sandbox_profile
    ? NOT_APPLIED_KEY[data.sandbox_profile]
    : "trust.notAppliedNeutral";

  const act = async (row: Row, action: "confirm" | "revoke") => {
    const prompt = action === "confirm" ? "trust.confirmPrompt" : "trust.revokePrompt";
    if (!window.confirm(t(prompt, { path: row.path }))) return;
    setBusy(row.path);
    try {
      if (action === "confirm") {
        await confirmProgram(row.path, row.label);
        toast.success(t("trust.toast.confirmed", { path: row.path }));
      } else {
        await revokeProgram(row.path);
        toast.success(t("trust.toast.revoked", { path: row.path }));
      }
    } catch (e) {
      toast.error(t("trust.toast.failed", { error: errorText(e) }));
    } finally {
      setBusy(null);
      await load();
    }
  };

  return (
    <SettingsPageFrame
      title={t("trust.title")}
      toolbar={
        <div className="flex flex-col gap-1.5 text-[13px] text-fg-muted">
          <p>{t("trust.note")}</p>
          <p data-testid="trust-limit">{t("trust.limit")}</p>
          {data && <p data-testid="trust-not-applied">{t(notAppliedKey)}</p>}
          {data && (
            <div data-testid="trust-counts" className="tabular-nums">
              {t("trust.counts", { found: data.candidates.length, confirmed })}
            </div>
          )}
        </div>
      }
    >
      <div className="min-h-0 flex-1 overflow-auto rounded-xl border border-line bg-card">
        {error ? (
          <EmptyState>{t("trust.unavailable", { error })}</EmptyState>
        ) : !data ? (
          <EmptyState>{t("trust.loading")}</EmptyState>
        ) : rows.length === 0 ? (
          <EmptyState>{t("trust.empty")}</EmptyState>
        ) : (
          <table className="w-full min-w-[640px] border-separate border-spacing-0 text-left text-[13px] text-secondary-foreground">
            <thead>
              <tr>
                {COLUMNS.map((c) => (
                  <th
                    key={c}
                    scope="col"
                    className="sticky top-0 z-10 border-b border-line bg-surface-2 px-3 py-2 text-[12px] font-medium whitespace-nowrap text-fg-muted"
                  >
                    {t(c)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.path} data-testid={`program-row-${r.path}`} className="hover:bg-hover">
                  <td className={cn(CELL, "min-w-[220px]")}>
                    <div className="text-[14px] font-medium text-foreground">{r.label}</div>
                    <div className="font-mono text-[11px] break-all text-fg-subtle">{r.path}</div>
                  </td>
                  <td className={cn(CELL, "font-mono text-[12px] whitespace-nowrap")}>
                    {r.version ?? "—"}
                  </td>
                  <td className={cn(CELL, "whitespace-nowrap")}>{t(r.foundBy)}</td>
                  <td className={CELL}>
                    <StatusPill status={r.state} tone={STATE[r.state].tone} label={t(STATE[r.state].key)} />
                    {r.state === "stale" && (
                      <div className="mt-1 text-[12px] text-warning">{t("trust.staleHint")}</div>
                    )}
                  </td>
                  <td className={CELL}>
                    {r.state === "confirmed" ? (
                      <Button
                        variant="ghost"
                        size="sm"
                        className="-my-1 h-7 px-2 text-[13px] text-destructive"
                        disabled={busy === r.path}
                        onClick={() => void act(r, "revoke")}
                      >
                        {t("trust.revoke")}
                      </Button>
                    ) : r.state === "missing" ? (
                      <span className="text-fg-subtle">—</span>
                    ) : (
                      <Button
                        variant="outline"
                        size="sm"
                        className="-my-1 h-7 px-2 text-[13px]"
                        disabled={busy === r.path}
                        onClick={() => void act(r, "confirm")}
                      >
                        {t(r.state === "unconfirmed" ? "trust.confirm" : "trust.reconfirm")}
                      </Button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </SettingsPageFrame>
  );
}
