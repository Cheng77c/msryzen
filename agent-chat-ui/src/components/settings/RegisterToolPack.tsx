// 注册工具（设计稿 §2.5）：选本地工具包文件夹 → 只读检查 → 报告 → 注册。
// 检查有 errors 时不许注册；带示例时默认先用示例跑一次。后端拒绝（400 检查
// 未通过 / 409 重名 / 422 示例没跑通）时把它给的原因留在报告里。
"use client";

import React, { useEffect, useState } from "react";
import { toast } from "sonner";

import { FileTreeBrowser } from "@/components/thread/file-tree-browser";
import { Button } from "@/components/ui/button";
import {
  inspectToolPack,
  registerToolPack,
  type PackInspectReport,
} from "@/lib/tool-registry/registry";
import { useT, type TranslationKey } from "@/i18n";
import { useToolAvailabilityT } from "@/i18n/tool-availability";

const REFUSAL_TITLE: Record<number, TranslationKey> = {
  400: "pack.refusal.inspection",
  409: "pack.refusal.nameTaken",
  422: "pack.refusal.exampleFailed",
};

const errorText = (e: unknown) => (e instanceof Error ? e.message : String(e));

function formatSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

/** Renders as flex items of the caller's header row: the button in line, the
 *  report card on a row of its own (`basis-full`). `pickerContainer` is where
 *  the folder picker portals to — the settings dialog's content element. */
export function RegisterToolPack({
  onRegistered,
  pickerContainer,
}: {
  onRegistered: (name: string) => void;
  pickerContainer?: Element | null;
}) {
  const t = useT();
  // D116 的「依赖无法确认」文案还住在轨道分片里（主词典归集成负责人串行改）。
  const ta = useToolAvailabilityT();
  const [browsing, setBrowsing] = useState(false);
  // Esc closes the picker before the dialog around it. Radix listens on the
  // document in the capture phase; the window's capture phase runs first.
  useEffect(() => {
    if (!browsing) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      e.stopPropagation();
      setBrowsing(false);
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [browsing]);
  const [inspecting, setInspecting] = useState(false);
  const [report, setReport] = useState<{ path: string; data: PackInspectReport } | null>(null);
  const [smoke, setSmoke] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [refusal, setRefusal] = useState<{ status: number; reasons: string[] } | null>(null);

  const inspect = async (path: string) => {
    setBrowsing(false);
    setReport(null);
    setRefusal(null);
    setInspecting(true);
    try {
      setReport({ path, data: await inspectToolPack(path) });
      setSmoke(true);
    } catch (e) {
      toast.error(t("pack.inspectFailed", { error: errorText(e) }));
    } finally {
      setInspecting(false);
    }
  };

  const submit = async () => {
    if (!report) return;
    setSubmitting(true);
    setRefusal(null);
    try {
      const res = await registerToolPack(report.path, !!report.data.has_example && smoke);
      if (res.ok) {
        toast.success(
          t(
            res.smoke.ran ? "pack.toast.registeredSmoke" : "pack.toast.registered",
            { label: res.tool.label },
          ),
        );
        setReport(null);
        onRegistered(res.tool.name);
      } else {
        setRefusal({ status: res.status, reasons: res.reasons });
      }
    } catch (e) {
      setRefusal({ status: 0, reasons: [errorText(e)] });
    } finally {
      setSubmitting(false);
    }
  };

  const r = report?.data;
  const blocked = !r || !r.ok || r.errors.length > 0;

  return (
    <>
      <Button
        variant="outline"
        size="sm"
        disabled={inspecting}
        onClick={() => setBrowsing(true)}
      >
        {inspecting ? t("pack.inspecting") : t("pack.registerButton")}
      </Button>

      {report && r && (
        <div
          data-testid="pack-report"
          className="basis-full rounded-xl border border-line bg-card p-3 text-[13px] text-fg-muted"
        >
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <span className="text-[14px] font-medium text-foreground">
              {r.label ?? r.name ?? t("pack.fallbackName")}
            </span>
            <span className="truncate font-mono text-[11px] text-fg-subtle" title={report.path}>
              {report.path}
            </span>
          </div>

          {r.errors.length > 0 && (
            <ul data-testid="pack-report-errors" className="mt-2 list-disc pl-5 text-destructive">
              {r.errors.map((e) => (
                <li key={e}>{e}</li>
              ))}
            </ul>
          )}

          <dl className="mt-2 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1">
            <dt className="text-fg-subtle">{t("common.name")}</dt>
            <dd>{r.name ?? "—"}</dd>
            <dt className="text-fg-subtle">{t("common.version")}</dt>
            <dd>{r.version || "—"}</dd>
            <dt className="text-fg-subtle">{t("common.params")}</dt>
            <dd>
              {r.params_count != null
                ? t("pack.paramsCount", { n: r.params_count })
                : "—"}
            </dd>
            <dt className="text-fg-subtle">{t("common.inputs")}</dt>
            <dd>
              {r.inputs
                ?.map((i) => i.role ?? i.type)
                .join(t("common.listSeparator")) || "—"}
            </dd>
            <dt className="text-fg-subtle">{t("common.outputs")}</dt>
            <dd>
              {r.outputs
                ?.map((o) => o.pattern ?? o.type)
                .join(t("common.listSeparator")) || "—"}
            </dd>
            <dt className="text-fg-subtle">{t("pack.field.envCheck")}</dt>
            <dd className={r.availability?.available === false ? "text-warning" : undefined}>
              {!r.availability
                ? "—"
                : r.availability.available
                  ? t("pack.env.runnable")
                  : r.availability.verified === false
                    // 「无法确认」不是「不可用」：程序没丢，是检查看不见它（D116）。
                    ? ta("pack.env.unverified", {
                        reasons: r.availability.reasons.join(t("common.semicolonSeparator")),
                      })
                    : t("pack.env.unavailable", {
                        reasons: r.availability.reasons.join(t("common.semicolonSeparator")),
                      })}
            </dd>
            <dt className="text-fg-subtle">{t("pack.field.example")}</dt>
            <dd>{r.has_example ? t("pack.example.has") : t("pack.example.none")}</dd>
            <dt className="text-fg-subtle">{t("pack.field.size")}</dt>
            <dd>{r.size_bytes != null ? formatSize(r.size_bytes) : "—"}</dd>
          </dl>

          {r.has_example && (
            <label className="mt-2 flex items-center gap-2 text-foreground">
              <input
                type="checkbox"
                checked={smoke}
                onChange={(e) => setSmoke(e.target.checked)}
              />
              {t("pack.smokeLabel")}
            </label>
          )}

          {refusal && (
            <div data-testid="pack-refusal" className="mt-2 text-destructive">
              <div className="font-medium">
                {t(REFUSAL_TITLE[refusal.status] ?? "pack.refusal.generic")}
              </div>
              <ul className="list-disc pl-5">
                {refusal.reasons.map((reason) => (
                  <li key={reason}>{reason}</li>
                ))}
              </ul>
            </div>
          )}

          <div className="mt-3 flex justify-end gap-2">
            <Button variant="outline" size="sm" onClick={() => setReport(null)}>
              {t("common.cancel")}
            </Button>
            <Button size="sm" disabled={blocked || submitting} onClick={() => void submit()}>
              {submitting ? t("pack.registering") : t("pack.register")}
            </Button>
          </div>
        </div>
      )}

      {browsing && (
        <FileTreeBrowser
          mode="directory"
          container={pickerContainer}
          onSelect={(path) => void inspect(path)}
          onCancel={() => setBrowsing(false)}
        />
      )}
    </>
  );
}
