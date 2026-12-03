// 设置 → 工具管理（设计稿 §2.5）。启用/停用对所有对话生效；对话工作区里的
// 工具只对本对话可见、不在全局管理范围，所以不给开关。「不可用」（环境）与
// 「已停用」（用户选择）各自显示、互不覆盖。加载失败的工具包没有 spec，
// 排在表格最前，用户注册的那些可以在这里删掉——否则界面上没有任何办法。
"use client";

import React, { useEffect, useMemo, useState } from "react";
import { useDemoSettingsReadOnly } from "@/lib/demo-mode";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import {
  deleteToolPack,
  isToolEnabled,
  loadRegistry,
  setToolEnabled,
  type InvalidPack,
  type RegistryTool,
  type ToolOrigin,
} from "@/lib/tool-registry/registry";
import { useToolRegistry } from "@/lib/tool-registry/useToolRegistry";
import {
  clearToolPath,
  redetectTools,
  supplyKind,
  supplySource,
  type SupplyAnswer,
} from "@/lib/tool-registry/supply";
import { useToolSupplyT } from "@/i18n/tool-supply";
import { useT, type TranslationKey } from "@/i18n";
import { useFamilyLabel } from "../thread/panels/base/lib/useFamilyLabel";
import { useToolAvailabilityT, type ToolAvailabilityKey } from "@/i18n/tool-availability";
import type { ToolSupplyKey } from "@/i18n/tool-supply";
import { cn } from "@/lib/utils";
import { RegisterToolPack } from "./RegisterToolPack";
import { LicenseDialog, PathDialog, supplyErrorText } from "./ToolSupplyDialogs";
import { DetectOnlyList, ToolSupplyNotices } from "./ToolSupplyPanels";
import { useSupplyState } from "./useSupplyState";
import {
  EmptyState,
  InvalidReason,
  SettingsPageFrame,
  StatusPill,
  type SettingsStatusTone,
} from "./shared";

type StatusFilter =
  | "all" | "enabled" | "disabled" | "unavailable" | "unverified" | "unproven";

const FILTERS: {
  id: StatusFilter;
  // 同 `PILL`：`unverified` 的文案还住在轨道分片里，集成时折回主词典再收窄。
  labelKey: TranslationKey | ToolAvailabilityKey;
  keep: (t: RegistryTool) => boolean;
}[] = [
  { id: "all", labelKey: "tools.filter.all", keep: () => true },
  { id: "enabled", labelKey: "tools.filter.enabled", keep: isToolEnabled },
  { id: "disabled", labelKey: "tools.filter.disabled", keep: (t) => !isToolEnabled(t) },
  // 「检查发现了阻碍」与「检查看不到真正要跑的程序」分成两个筛选项：把它们并成
  // 一项，就等于在界面上重演 D116——两种不同的现实投影成同一个结果。
  { id: "unavailable", labelKey: "tools.filter.unavailable",
    keep: (t) => !t.available && t.verified !== false },
  { id: "unverified", labelKey: "tools.filter.unverified",
    keep: (t) => t.verified === false },
  // 与上面两项是**正交的另一个维度**：那两项说依赖看不看得见，这一项说行为有没有
  // 被真跑验证过。一个包可以依赖齐备、`available` 为真，却从未跑过示例。
  //
  // 只对 `origin === "user"` 成立：注册包才有一份可以被指纹的目录，内置与工作区
  // 的包没有，它们的 `verification` 永远是「没有记录」——不限定就会给三类工具
  // 集体挂上「未经验证」，把一个真实信号稀释成噪声。
  { id: "unproven", labelKey: "tools.filter.unproven",
    keep: (t) => t.origin === "user" && t.verification?.kind === "unassessed"
      && t.verification.record_presence !== "present" },
];

const ORIGIN_LABEL: Record<ToolOrigin, TranslationKey> = {
  builtin: "tools.origin.builtin",
  workspace: "tools.origin.workspace",
  user: "tools.origin.user",
};

const COLUMN_KEYS: TranslationKey[] = [
  "tools.column.tool",
  "tools.column.family",
  "tools.column.version",
  "tools.column.status",
  "tools.column.enabled",
  "tools.column.actions",
];

// Same grouping as the workbench palette: panel tags say where a tool shows
// up, the first remaining family tag says what it does.
const PANEL_TAGS = new Set(["top-down", "bottom-up"]);
const groupOf = (t: RegistryTool) => t.family.find((f) => !PANEL_TAGS.has(f)) ?? "other";

type Status =
  | "available" | "unavailable" | "unverified" | "disabled" | "invalid"
  | "unproven" | "unprovenUnknown" | "missing" | "unconfirmed" | "scanning";

// 五种状态各自叫什么、算共用骨架里哪一类语气。样式统一由 `shared/StatusPill`
// 给，这里不再自带一份。
//
// `unverified` 与 `unavailable` 共用 `warn`：`SettingsStatusTone` 只有四个值，
// 而那份文件顶上写明新增 token 归集成负责人、轨道不要自己加。两者靠**文字**
// 区分——`StatusPill` 的约定本来就是「颜色之外一定还有文字」。区分是必须的：
// 「检查发现程序不在」和「检查看不到真正要跑的程序」把人引向完全不同的排查
// 方向（D116）。
const PILL: Record<Exclude<Status, SupplyStatus>, { labelKey: TranslationKey | ToolAvailabilityKey;
                             tone: SettingsStatusTone }> = {
  available: { labelKey: "tools.status.available", tone: "ok" },
  unavailable: { labelKey: "tools.status.unavailable", tone: "warn" },
  unverified: { labelKey: "tools.status.unverified", tone: "warn" },
  disabled: { labelKey: "tools.status.disabled", tone: "off" },
  invalid: { labelKey: "tools.status.invalid", tone: "error" },
  // 同样复用 `warn`：`SettingsStatusTone` 四个值、新增 token 归集成负责人，
  // 轨道不自己加（与 `unverified` 的处置一致），靠文字区分。
  unproven: { labelKey: "tools.status.unproven", tone: "warn" },
  // 「读不到记录」与「读了、没有记录」是两件事——前者我们没看成，后者我们看了。
  unprovenUnknown: { labelKey: "tools.status.unprovenUnknown", tone: "warn" },
};

/** 文案还住在轨道分片里的那几个状态。
 *
 *  先前这里是 `status === "unverified"` 一个单值判断，而 `PILL[...]` 两边都被
 *  `as` 强转，**新增一个分片状态不会让 tsc 变红，只会在运行时去主词典查一个不
 *  存在的键**。改成集合，是因为会静默出错的判断不该写成只覆盖当时那一个值。 */
/** The states S13 added; their words live in `i18n/tool-supply.ts`. */
type SupplyStatus = "missing" | "unconfirmed" | "scanning";
const SUPPLY_PILL: Record<SupplyStatus, { key: ToolSupplyKey; tone: SettingsStatusTone }> = {
  missing: { key: "supply.status.missing", tone: "warn" },
  unconfirmed: { key: "supply.status.unconfirmed", tone: "warn" },
  scanning: { key: "supply.status.scanning", tone: "warn" },
};

const SHARD_STATUSES = new Set<Status>([
  "unverified", "unproven", "unprovenUnknown",
]);

function ToolStatusPill({ status }: { status: Status }) {
  const tr = useT();
  const tsp = useToolSupplyT();
  // 所有 hook 都在提前返回之前：pill 在状态间切换时，hook 的个数与顺序不变。
  const ta = useToolAvailabilityT();
  if (status in SUPPLY_PILL) {
    const p = SUPPLY_PILL[status as SupplyStatus];
    return <StatusPill status={status} tone={p.tone} label={tsp(p.key)} />;
  }
  // `unverified` 的文案还住在轨道分片里（主词典归集成负责人串行改），所以按
  // 状态选 translator——集成时两张表折回主词典，这里换回单个 `tr` 即可。
  return (
    <StatusPill
      status={status}
      tone={PILL[status as keyof typeof PILL].tone}
      label={
        SHARD_STATUSES.has(status)
          ? ta(PILL[status as keyof typeof PILL].labelKey as ToolAvailabilityKey)
          : tr(PILL[status as keyof typeof PILL].labelKey as TranslationKey)
      }
    />
  );
}

const CELL = "border-b border-line px-3 py-2 align-top";

/** A pack directory the loader refused. It has no spec, so there is no label,
 *  family, version or switch — only its folder name, why it was refused, and
 *  (for a user pack) the delete that gets it off the machine. */
function InvalidRow({
  pack,
  onDelete,
}: {
  pack: InvalidPack;
  onDelete: () => void;
}) {
  const tr = useT();
  return (
    <tr data-testid={`tool-row-${pack.name}`} className="hover:bg-hover">
      <td className={cn(CELL, "min-w-[180px]")}>
        <div className="font-mono text-[13px] text-foreground">{pack.name}</div>
        <div className="mt-0.5 text-[12px] text-fg-subtle">
          {tr("tools.invalidRow.hint")}
        </div>
      </td>
      <td className={cn(CELL, "whitespace-nowrap")} title={pack.path}>
        <div>—</div>
        <div className="mt-0.5 text-[12px] text-fg-subtle">
          {ORIGIN_LABEL[pack.origin] ? tr(ORIGIN_LABEL[pack.origin]) : pack.origin}
        </div>
      </td>
      <td className={cn(CELL, "font-mono text-[12px] whitespace-nowrap")}>—</td>
      <td className={CELL}>
        <ToolStatusPill status="invalid" />
        <InvalidReason name={pack.name} reason={pack.reason} />
      </td>
      <td className={CELL}>
        <span className="text-fg-subtle">—</span>
      </td>
      <td className={CELL}>
        {pack.origin === "user" ? (
          <Button
            variant="ghost"
            size="sm"
            className="-my-1 h-7 px-2 text-[13px] text-destructive"
            onClick={onDelete}
          >
            {tr("common.delete")}
          </Button>
        ) : (
          <span className="text-fg-subtle">—</span>
        )}
      </td>
    </tr>
  );
}

const errorText = (e: unknown) => (e instanceof Error ? e.message : String(e));

export function ToolManagement({
  threadId,
  pickerContainer,
}: {
  threadId: string | null;
  /** Passed on to 注册工具's folder picker; see RegisterToolPack. */
  pickerContainer?: Element | null;
}) {
  // `t` 在这个文件里是 RegistryTool 的循环变量，翻译函数只好叫 `tr`。
  const tr = useT();
  // D116 的「依赖未确认」文案还住在轨道分片里（主词典归集成负责人串行改）。
  const ta = useToolAvailabilityT();
  const familyLabel = useFamilyLabel();
  const registry = useToolRegistry(threadId);
  const tools = registry.tools;
  const tsp = useToolSupplyT();
  // The machine scan: asked on open, and again until it has finished; the table is
  // read again when it does.
  const scan = useSupplyState(() => void loadRegistry(threadId ?? null, true));
  // 失败与「还在检测」分开：失败不会自己结束，提示用户重新检测，而不是一直说「尚未完成」。
  // 公开演示部署里设置只读（后端回 403）：不给出注定失败的按钮。
  const readOnly = useDemoSettingsReadOnly();
  const scanFailed = scan.state !== null && !scan.state.complete && !!scan.state.failed;
  const scanUnfinished = scan.state !== null && !scan.state.complete && !scanFailed;
  // Supply writes: one at a time per tool (a button is off while its call is out),
  // and one re-detect at a time. A change is shown only after the table was read again.
  const [busyTools, setBusyTools] = useState<Record<string, boolean>>({});
  const [redetecting, setRedetecting] = useState(false);
  const [dialog, setDialog] = useState<
    { kind: "path" | "license"; tool: RegistryTool } | null
  >(null);
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState<StatusFilter>("all");
  // A switch shows the state asked for while its PUT is in flight. Dropping
  // the entry afterwards hands the row back to the registry: reloaded on
  // success, unchanged on failure — which is the rollback.
  const [pending, setPending] = useState<Record<string, boolean>>({});
  // The tool just registered: shown whatever the filter was, and scrolled to.
  const [highlight, setHighlight] = useState<string | null>(null);
  useEffect(() => {
    if (!highlight) return;
    document
      .querySelector('[data-highlighted="true"]')
      ?.scrollIntoView?.({ block: "nearest" });
  }, [highlight]);
  const onRegistered = (name: string) => {
    setFilter("all");
    setQuery("");
    setHighlight(name);
  };

  const afterSupplyChange = async (_answer: SupplyAnswer) => {
    await loadRegistry(threadId ?? null, true);
  };
  const closeAfterSave = (key: ToolSupplyKey, label: string) => async (answer: SupplyAnswer) => {
    await afterSupplyChange(answer);
    toast.success(tsp(key, { tool: label }));
    setDialog(null);
  };

  const clearPath = async (t: RegistryTool) => {
    if (busyTools[t.name]) return;
    setBusyTools((b) => ({ ...b, [t.name]: true }));
    try {
      await afterSupplyChange(await clearToolPath(t.name, threadId ?? null));
      toast.success(tsp("supply.toast.pathCleared", { tool: t.label }));
    } catch (e) {
      toast.error(supplyErrorText(e, tsp));
    } finally {
      setBusyTools(({ [t.name]: _done, ...rest }) => rest);
    }
  };

  const redetect = async () => {
    if (redetecting) return;
    setRedetecting(true);
    try {
      const out = await redetectTools();
      await loadRegistry(threadId ?? null, true);
      void scan.refresh();
      if (out.complete) toast.success(tsp("supply.toast.redetected", { found: out.found }));
      else toast.error(tsp("supply.toast.redetectPartial"));
    } catch (e) {
      toast.error(supplyErrorText(e, tsp));
    } finally {
      setRedetecting(false);
    }
  };

  const disabledCount = tools.filter((t) => !isToolEnabled(t)).length;
  const unavailableCount = tools.filter((t) => !t.available).length;
  const invalid = registry.invalid;

  // A 功能族 column instead of group header rows: every row stays
  // self-describing when a search or filter leaves only a few, and the table
  // keeps one <tr> per tool. Rows still cluster by family so neighbours match
  // the workbench palette.
  const visible = useMemo(() => {
    const q = query.trim().toLowerCase();
    const keep = FILTERS.find((f) => f.id === filter)!.keep;
    const out = new Map<string, RegistryTool[]>();
    for (const t of tools) {
      if (!keep(t)) continue;
      if (q && ![t.name, t.label, ...t.family].some((s) => s.toLowerCase().includes(q))) {
        continue;
      }
      const g = groupOf(t);
      out.set(g, [...(out.get(g) ?? []), t]);
    }
    return [...out.values()].flat();
  }, [tools, query, filter]);

  // Failed packs have no 启用 state, so the two switch filters exclude them;
  // 全部 and 不可用 both show them, because a pack that will not load is the
  // strongest form of unavailable.
  const visibleInvalid = useMemo(() => {
    if (filter === "enabled" || filter === "disabled") return [];
    const q = query.trim().toLowerCase();
    return invalid.filter((p) => !q || p.name.toLowerCase().includes(q));
  }, [invalid, query, filter]);

  const toggle = async (t: RegistryTool, enabled: boolean) => {
    setPending((p) => ({ ...p, [t.name]: enabled }));
    try {
      await setToolEnabled(t.name, enabled);
    } catch (e) {
      toast.error(
        tr(enabled ? "tools.toast.enableFailed" : "tools.toast.disableFailed", {
          label: t.label,
          error: errorText(e),
        }),
      );
    } finally {
      setPending(({ [t.name]: _settled, ...rest }) => rest);
    }
  };

  /** Delete a user pack — a registered tool, or a directory that failed to
   *  load and so never became one. The call names where the row sits, not only
   *  what it is called: a workspace draft that shares a registered pack's name
   *  is exactly the case the name alone got wrong. `deleteToolPack` reloads the
   *  registry on success, so the table follows without reopening settings. */
  const remove = async (
    name: string,
    label: string,
    confirmKey: TranslationKey,
    origin: ToolOrigin,
  ) => {
    if (!window.confirm(tr(confirmKey, { label }))) {
      return;
    }
    try {
      await deleteToolPack(name, origin);
      toast.success(tr("tools.toast.deleted", { label }));
    } catch (e) {
      toast.error(tr("tools.toast.deleteFailed", { label, error: errorText(e) }));
    }
  };

  return (
    <SettingsPageFrame
      title={tr("tools.title")}
      toolbar={
        <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
          <div data-testid="tool-counts" className="text-[13px] whitespace-nowrap text-fg-muted tabular-nums">
            {tr("tools.counts", {
              total: tools.length,
              disabled: disabledCount,
              unavailable: unavailableCount,
            })}
            {invalid.length > 0 &&
              ` · ${tr("tools.countsInvalid", { n: invalid.length })}`}
          </div>
          <Input
            placeholder={tr("tools.searchPlaceholder")}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            className="h-8 w-56 max-w-full bg-background text-[13px]"
          />
          <div className="inline-flex max-w-full flex-wrap rounded-lg bg-muted p-0.5" role="group" aria-label={tr("tools.filterAria")}>
            {FILTERS.map((f) => (
              <button
                key={f.id}
                type="button"
                aria-pressed={filter === f.id}
                onClick={() => setFilter(f.id)}
                className={cn(
                  "rounded-md px-2.5 py-1 text-[13px] whitespace-nowrap text-fg-muted transition-colors",
                  filter === f.id && "bg-card font-medium text-foreground shadow-xs",
                )}
              >
                {f.id === "unverified" || f.id === "unproven"
                  ? ta(f.labelKey as ToolAvailabilityKey)
                  : tr(f.labelKey as TranslationKey)}
              </button>
            ))}
          </div>
          <span className="flex-1" />
          {!readOnly && (
            <>
              <Button
                variant="outline" size="sm" disabled={redetecting}
                onClick={() => void redetect()}
              >
                {redetecting ? tsp("supply.action.redetecting") : tsp("supply.action.redetect")}
              </Button>
              <RegisterToolPack onRegistered={onRegistered} pickerContainer={pickerContainer} />
            </>
          )}
        </div>
      }
    >

      <ToolSupplyNotices
        warnings={registry.warnings}
        configWarnings={registry.configWarnings}
        scanUnfinished={scanUnfinished}
        scanFailed={scanFailed}
        readOnly={readOnly}
      />
      <div className="min-h-0 flex-1 overflow-auto rounded-xl border border-line bg-card">
        {tools.length === 0 ? (
          <EmptyState>
            {registry.error
              ? tr("tools.registryUnavailable", { error: registry.error })
              : tr("tools.loading")}
          </EmptyState>
        ) : visible.length === 0 && visibleInvalid.length === 0 ? (
          <EmptyState>{tr("tools.empty")}</EmptyState>
        ) : (
          <table className="w-full min-w-[640px] border-separate border-spacing-0 text-left text-[13px] text-secondary-foreground tabular-nums">
            <thead>
              <tr>
                {COLUMN_KEYS.map((c) => (
                  <th
                    key={c}
                    scope="col"
                    className="sticky top-0 z-10 border-b border-line bg-surface-2 px-3 py-2 text-[12px] font-medium whitespace-nowrap text-fg-muted"
                  >
                    {tr(c)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {visibleInvalid.map((p) => (
                <InvalidRow
                  key={`invalid-${p.name}`}
                  pack={p}
                  onDelete={() =>
                    void remove(
                      p.name, p.name, "tools.confirm.deleteInvalidPack", p.origin,
                    )
                  }
                />
              ))}
              {visible.map((t) => {
                const enabled = pending[t.name] ?? isToolEnabled(t);
                const managed = t.origin !== "workspace";
                // The supply state, without the switch: that is its own pill above.
                const kind = supplyKind({
                  ...t, enabled: true,
                  state: t.state === "disabled" ? undefined : t.state,
                  source: t.source === "disabled" ? undefined : t.source,
                });
                const source = supplySource(t);
                const license = t.supply?.license ?? null;
                const cell = CELL;
                return (
                  <tr
                    key={t.name}
                    data-testid={`tool-row-${t.name}`}
                    data-highlighted={highlight === t.name || undefined}
                    className={cn(
                      "hover:bg-card",
                      highlight === t.name && "bg-brand/[0.08] hover:bg-brand/[0.08]",
                    )}
                  >
                    <td className={cn(cell, "min-w-[150px]")}>
                      <div className="text-[14px] font-medium text-foreground">{t.label}</div>
                      <div className="font-mono text-[11px] text-fg-subtle">{t.name}</div>
                      {!managed && (
                        <div className="mt-0.5 text-[12px] text-fg-subtle">
                          {tr("tools.row.workspaceHint")}
                        </div>
                      )}
                      {managed && t.family.includes("convert") && (
                        <div className="mt-0.5 text-[12px] text-fg-subtle">
                          {tr("tools.row.upstreamHint")}
                        </div>
                      )}
                    </td>
                    <td className={cn(cell, "whitespace-nowrap")}>
                      <div>{familyLabel(groupOf(t))}</div>
                      <div className="mt-0.5 text-[12px] text-fg-subtle">
                        {ORIGIN_LABEL[t.origin] ? tr(ORIGIN_LABEL[t.origin]) : t.origin}
                      </div>
                    </td>
                    <td className={cn(cell, "font-mono text-[12px] whitespace-nowrap")}>
                      {t.version || "—"}
                    </td>
                    <td className={cell}>
                      <div className="flex flex-wrap gap-1">
                        {!enabled && <ToolStatusPill status="disabled" />}
                        {(enabled || kind !== "ok") && kind === "unverified" && (
                          <ToolStatusPill status={scanUnfinished ? "scanning" : "unverified"} />
                        )}
                        {(enabled || kind !== "ok") && kind === "broken" && (
                          <ToolStatusPill status="unavailable" />
                        )}
                        {(enabled || kind !== "ok") && kind === "missing" && (
                          <ToolStatusPill status="missing" />
                        )}
                        {(enabled || kind !== "ok") && kind === "unconfirmed" && (
                          <ToolStatusPill status="unconfirmed" />
                        )}
                        {enabled && kind === "ok" && <ToolStatusPill status="available" />}
                        {/* 正交维度，故并列而非并入上面那组互斥分支：依赖看得见
                            （available）与行为被真跑验证过，是两件独立的事。
                            限定 origin === "user"——只有注册包有一份可被指纹的
                            目录，内置／工作区包的「没有记录」是常态而非信号。 */}
                        {t.origin === "user" &&
                          t.verification?.kind === "unassessed" &&
                          t.verification.record_presence === "absent" && (
                            <ToolStatusPill status="unproven" />
                          )}
                        {t.origin === "user" &&
                          t.verification?.kind === "unassessed" &&
                          t.verification.record_presence === "unknown" && (
                            <ToolStatusPill status="unprovenUnknown" />
                          )}
                      </div>
                      {source && (
                        <div
                          data-testid={`tool-source-${t.name}`}
                          className="mt-1 text-[12px] text-fg-muted"
                        >
                          {tsp(`supply.source.${source}` as ToolSupplyKey)}
                        </div>
                      )}
                      {t.supply?.path && (
                        <div
                          data-testid={`tool-path-${t.name}`}
                          className="mt-0.5 max-w-[200px] truncate font-mono text-[11px] text-fg-subtle"
                          title={t.supply.path}
                        >
                          {t.supply.path}
                          {t.supply.version && ` · ${tsp("supply.path.version", { version: t.supply.version })}`}
                        </div>
                      )}
                      {kind === "unconfirmed" && (
                        <div className="mt-0.5 text-[12px] text-fg-subtle">
                          {tsp("supply.unconfirmed.hint")}
                        </div>
                      )}
                      {license && license.required && (
                        <div className="mt-0.5 text-[12px] text-fg-muted">
                          {tsp(license.confirmed ? "supply.license.state.confirmed" : "supply.license.state.unconfirmed")}
                          {license.problem && ` · ${license.problem}`}
                        </div>
                      )}
                      {t.config_note && (
                        <div className="mt-0.5 text-[12px] text-warning" title={t.config_note}>
                          <span data-testid={`tool-config-note-${t.name}`}>{tsp("supply.configNote.badge")}</span>
                          {` · ${t.config_note}`}
                        </div>
                      )}
                      {!t.available && t.unavailable_reason && (
                        <div
                          className="mt-1 max-w-[220px] truncate text-[12px] text-warning"
                          title={t.unavailable_reason}
                        >
                          {t.unavailable_reason}
                        </div>
                      )}
                    </td>
                    <td className={cell}>
                      {managed ? (
                        <Switch
                          disabled={readOnly}
                          aria-label={tr("tools.row.enableAria", { label: t.label })}
                          checked={enabled}
                          onCheckedChange={(v) => void toggle(t, v)}
                        />
                      ) : (
                        <span className="text-fg-subtle">—</span>
                      )}
                    </td>
                    <td className={cell}>
                      {readOnly ? (
                        <span className="text-fg-subtle">—</span>
                      ) : (
                      <div className="flex flex-wrap items-center gap-1">
                      <Button
                        variant="ghost" size="sm" className="-my-1 h-7 px-2 text-[13px]"
                        disabled={!!busyTools[t.name]}
                        onClick={() => setDialog({ kind: "path", tool: t })}
                      >
                        {tsp("supply.action.setPath")}
                      </Button>
                      {!!t.configured_path && (
                        <Button
                          variant="ghost" size="sm" className="-my-1 h-7 px-2 text-[13px]"
                          disabled={!!busyTools[t.name]}
                          onClick={() => void clearPath(t)}
                        >
                          {tsp("supply.action.clearPath")}
                        </Button>
                      )}
                      {license && license.required && (
                        <Button
                          variant="ghost" size="sm" className="-my-1 h-7 px-2 text-[13px]"
                          disabled={!!busyTools[t.name]}
                          onClick={() => setDialog({ kind: "license", tool: t })}
                        >
                          {tsp("supply.action.license")}
                        </Button>
                      )}
                      {t.origin === "user" && (
                        <Button
                          variant="ghost"
                          size="sm"
                          className="-my-1 h-7 px-2 text-[13px] text-destructive"
                          onClick={() =>
                            void remove(
                              t.name, t.label, "tools.confirm.deleteUserTool", t.origin,
                            )
                          }
                        >
                          {tr("common.delete")}
                        </Button>
                      )}
                      </div>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </div>
      <DetectOnlyList items={scan.state?.detect_only ?? []} />
      {dialog?.kind === "path" && (
        <PathDialog
          tool={dialog.tool.name}
          label={dialog.tool.label}
          threadId={threadId ?? null}
          platform={scan.state?.platform}
          pickerContainer={pickerContainer}
          onClose={() => setDialog(null)}
          onSaved={closeAfterSave("supply.toast.pathSaved", dialog.tool.label)}
        />
      )}
      {dialog?.kind === "license" && (
        <LicenseDialog
          tool={dialog.tool.name}
          label={dialog.tool.label}
          threadId={threadId ?? null}
          initialConfirmed={dialog.tool.supply?.license?.confirmed ?? false}
          initialExpires={dialog.tool.supply?.license?.expires ?? null}
          onClose={() => setDialog(null)}
          onSaved={closeAfterSave("supply.toast.licenseSaved", dialog.tool.label)}
        />
      )}
    </SettingsPageFrame>
  );
}
