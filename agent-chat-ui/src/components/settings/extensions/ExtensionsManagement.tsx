// 设置 → 连接（设计稿 settings-extensibility.md §3.3、§3.7；后端契约见
// `topdown_agent/api/extensions.py` 的模块 docstring）。
//
// 三件事是后端 docstring 写死的，不是这一页自己的选择：
//
// 1. **状态有四个值，`invalid` 不是「什么都没有」。** 条目畸形或起不来的那台，
//    必须连同原因一起显示——这正是 `service/registry.py:60-61` 为工具包点名的
//    那个错误。所以坏条目排在最前、原因**整段**显示：不截断、不塞进 `title`。
//    这一处是本页**唯一**没有沿用 `shared/InvalidReason` 的地方，那个组件把原因
//    截到 220px 再挂 `title`，与「完整显示」直接冲突；testid 仍按它的约定叫
//    `invalid-reason-<名字>`，e2e 定位方式不变。
// 2. **GET 不连接。** 渲染这一页不得去启动每一台已配置的服务器然后干等——
//    进页面那一发请求不带 `probe`，「测试连接」按钮那一发才带 `probe=true`，
//    它是这里唯一会连接的东西。开关成功后的重拉同样不带。
// 3. **开关只写一个布尔。** 命令、凭据、暴露的工具清单都在配置文件里由人维护，
//    这一页没有任何编辑入口（`permissions._protected_config_denial` 连 agent
//    自己都拦着）。界面上因此写明这一点，而不是留一个点不动的按钮。
//
// 界面用词按设计稿 §3.7：不出现 server / MCP / stdio / transport 这类协议词，
// 这一节叫「连接」。`transport` 后端给了，本页**故意不显示**——用户配置时写的
// 是文件，读它对用户没有意义，而它正好是那类协议词。
"use client";

import React, { useEffect, useState } from "react";
import { toast } from "sonner";

import { Switch } from "@/components/ui/switch";
import {
  useSettingsExtensionsT,
  type SettingsExtensionsKey,
} from "@/i18n/settings-extensions";
import { cn } from "@/lib/utils";

import { EmptyState, SettingsPageFrame, StatusPill, type SettingsStatusTone } from "../shared";

/** 后端 docstring 里的四个值，一个不多一个不少。 */
type ServerStatus = "configured" | "connected" | "invalid" | "disabled";

interface McpTool {
  name: string;
  /** 说明来自连接本身，没连过就是空串（后端 `_declared_tools` 的注释）。 */
  summary: string;
  risk: string;
}

interface McpServer {
  name: string;
  enabled: boolean;
  transport: string | null;
  status: ServerStatus;
  invalid_reason: string | null;
  tools: McpTool[];
  /** 配置里列了、连接实际没提供的那些。 */
  missing: string[];
}

const LIST_URL = "/api/extensions/mcp-servers";

/** 整份配置文件读不了时，后端把它记成这个名字的一条坏条目。它是内部占位符，
 *  界面上显示它指的东西。 */
const FILE_ENTRY = "<file>";

const STATUS_KEY: Record<ServerStatus, SettingsExtensionsKey> = {
  connected: "extensions.status.connected",
  configured: "extensions.status.configured",
  invalid: "extensions.status.invalid",
  disabled: "extensions.status.disabled",
};

/** 颜色不是唯一通道（09-20 cx 裁定：取消深色主题后状态必须同时给文字或图标）。
 *  四态各有各的说法，另外再给一个形状标记——实心圆 / 空心圆 / 三角 / 方块。 */
const STATUS_SHAPE: Record<ServerStatus, string> = {
  connected: "●",
  configured: "○",
  invalid: "▲",
  disabled: "■",
};

const STATUS_TONE: Record<ServerStatus, SettingsStatusTone> = {
  connected: "ok",
  configured: "off",
  invalid: "error",
  disabled: "off",
};

/** 未配置的风险按高算（后端 `policy.DEFAULT_RISK`，裁定 P2）。 */
const RISK_KEY: Record<string, SettingsExtensionsKey> = {
  low: "extensions.risk.low",
  medium: "extensions.risk.medium",
  high: "extensions.risk.high",
};

const RISK_TONE: Record<string, SettingsStatusTone> = {
  low: "off",
  medium: "warn",
  high: "error",
};

const CELL = "border-b border-border px-3 py-2 align-top";
const HEAD =
  "sticky top-0 z-10 border-b border-line bg-surface-2 px-3 py-2 text-[12px] font-medium whitespace-nowrap text-muted-foreground";

async function getJson<T>(url: string): Promise<T> {
  const res = await fetch(url, { cache: "no-store" });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return (await res.json()) as T;
}

const errorText = (e: unknown) => (e instanceof Error ? e.message : String(e));

/** 坏条目排最前：出错的东西不藏起来（设计稿 §3.3）。其余按后端给的顺序。 */
function ordered(servers: McpServer[]): McpServer[] {
  return [
    ...servers.filter((s) => s.status === "invalid"),
    ...servers.filter((s) => s.status !== "invalid"),
  ];
}

export function ExtensionsManagement() {
  const t = useSettingsExtensionsT();
  const [servers, setServers] = useState<McpServer[] | null>(null);
  const [failed, setFailed] = useState(false);
  const [probing, setProbing] = useState(false);
  // 一个开关在 PUT 飞在路上时显示「被要求的那个状态」；落地后把这一条丢掉，
  // 行就交回后端的数据——成功时是重拉来的新值，失败时是原来的值，这就是回滚。
  const [pending, setPending] = useState<Record<string, boolean>>({});
  const [opened, setOpened] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    // 进页面这一发**不带 probe**：渲染设置页不得去连接任何东西。
    getJson<{ servers: McpServer[] }>(LIST_URL)
      .then((data) => {
        if (!cancelled) setServers(data.servers ?? []);
      })
      .catch(() => {
        if (!cancelled) setFailed(true);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  /** 「测试连接」：这一页唯一会去连接的动作。 */
  const probe = async () => {
    setProbing(true);
    try {
      const data = await getJson<{ servers: McpServer[] }>(`${LIST_URL}?probe=true`);
      setServers(data.servers ?? []);
      setFailed(false);
      toast.success(t("extensions.probeDone"));
    } catch (e) {
      toast.error(t("extensions.probeFailed", { error: errorText(e) }));
    } finally {
      setProbing(false);
    }
  };

  const toggle = async (name: string, next: boolean) => {
    setPending((p) => ({ ...p, [name]: next }));
    try {
      const res = await fetch(`${LIST_URL}/${encodeURIComponent(name)}/enabled`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled: next }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      // 新状态由后端说了算：开回来的那台是「未连接」不是「已连接」（hub 是
      // 惰性的，第一次用才连），所以这里重拉而不是自己推算。仍然不带 probe。
      const data = await getJson<{ servers: McpServer[] }>(LIST_URL);
      setServers(data.servers ?? []);
    } catch (e) {
      toast.error(
        t(next ? "extensions.toast.enableFailed" : "extensions.toast.disableFailed", {
          name,
          error: errorText(e),
        }),
      );
    } finally {
      setPending(({ [name]: _settled, ...rest }) => rest);
    }
  };

  const rows = servers === null ? [] : ordered(servers);
  const invalidCount = rows.filter((s) => s.status === "invalid").length;

  return (
    <SettingsPageFrame
      title={t("extensions.title")}
      toolbar={
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
          <button
            type="button"
            data-testid="extensions-probe"
            onClick={() => void probe()}
            disabled={probing || servers === null}
            className="rounded-lg border border-border px-2.5 py-1 text-[13px] text-foreground hover:bg-muted disabled:opacity-50"
          >
            {probing ? t("extensions.probing") : t("extensions.probe")}
          </button>
          {/* 数据没到就不报数：先说「共 0 项」再跳成「共 4 项」等于先说了一句
              假话；读失败时也不报数，否则「读到 0 项」与「没读到」长得一样
              （记忆页同一条理由）。 */}
          {servers !== null && (
            <div
              data-testid="extensions-counts"
              className="text-[13px] whitespace-nowrap text-muted-foreground tabular-nums"
            >
              {t("extensions.counts", { total: rows.length })}
              {invalidCount > 0 &&
                ` · ${t("extensions.countsInvalid", { n: invalidCount })}`}
            </div>
          )}
        </div>
      }
    >
      <p className="text-[12px] text-muted-foreground">{t("extensions.note")}</p>
      <div className="min-h-0 flex-1 overflow-auto rounded-lg border border-border bg-card">
        {failed ? (
          <EmptyState>{t("extensions.unavailable")}</EmptyState>
        ) : servers === null ? (
          <EmptyState>{t("extensions.loading")}</EmptyState>
        ) : rows.length === 0 ? (
          <EmptyState>{t("extensions.empty")}</EmptyState>
        ) : (
          <table className="w-full min-w-[640px] border-separate border-spacing-0 text-left text-[13px] text-foreground">
            <thead>
              <tr>
                <th scope="col" className={HEAD}>{t("extensions.column.name")}</th>
                <th scope="col" className={HEAD}>{t("extensions.column.status")}</th>
                <th scope="col" className={HEAD}>{t("extensions.column.tools")}</th>
                <th scope="col" className={HEAD}>{t("extensions.column.enabled")}</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((s) => {
                const shown = pending[s.name] ?? s.enabled;
                const expanded = opened === s.name;
                const listable = s.tools.length > 0 || s.missing.length > 0;
                return (
                  <React.Fragment key={s.name}>
                    <tr data-testid={`extension-row-${s.name}`} className="hover:bg-muted">
                      <td className={cn(CELL, "min-w-[160px] font-medium")}>
                        {s.name === FILE_ENTRY ? t("extensions.invalid.file") : s.name}
                      </td>
                      <td className={CELL}>
                        <span
                          data-testid={`extension-status-${s.name}`}
                          className="inline-flex items-center gap-1.5"
                        >
                          <span
                            aria-hidden="true"
                            data-testid={`extension-shape-${s.name}`}
                            className="text-[11px] leading-none text-muted-foreground"
                          >
                            {STATUS_SHAPE[s.status]}
                          </span>
                          <StatusPill
                            status={s.status}
                            tone={STATUS_TONE[s.status]}
                            label={t(STATUS_KEY[s.status])}
                          />
                        </span>
                        {/* 原因整段显示。这一处不用 shared/InvalidReason：
                            那个组件截断 + tooltip，与后端契约要求的「完整显示」
                            冲突（见文件头第 1 条）。 */}
                        {s.invalid_reason && (
                          <div
                            data-testid={`invalid-reason-${s.name}`}
                            className="mt-1 max-w-[420px] text-[12px] break-words whitespace-pre-wrap text-danger"
                          >
                            {s.invalid_reason}
                          </div>
                        )}
                      </td>
                      <td className={cn(CELL, "whitespace-nowrap")}>
                        {listable ? (
                          <button
                            type="button"
                            data-testid={`extension-tools-${s.name}`}
                            aria-expanded={expanded}
                            aria-label={t(
                              expanded
                                ? "extensions.tools.collapseAria"
                                : "extensions.tools.expandAria",
                              { name: s.name },
                            )}
                            onClick={() => setOpened(expanded ? null : s.name)}
                            className="text-foreground underline-offset-4 hover:underline"
                          >
                            {t("extensions.tools.count", { n: s.tools.length })}
                          </button>
                        ) : (
                          <span className="text-muted-foreground">
                            {t("extensions.tools.none")}
                          </span>
                        )}
                      </td>
                      <td className={CELL}>
                        {/* 条目本身读不出来的那一条没有「启用」这个状态：往一份
                            解析不了的条目里写布尔改变不了任何事（工具包页对装不上
                            的包同样处理）。**判据是 `transport` 为空**，不是
                            `status === "invalid"`：后端把「条目畸形」与「起不来」
                            记成同一个状态，而只有前者的 `transport` 是 null
                            （`extensions.py:103` 那一段）。按状态判会把一台配置好
                            端、只是此刻连不上的连接也变成关不掉的——真浏览器里一跑
                            就看见了：它「测试连接」之前有开关，失败之后开关没了，
                            而那正是用户最想关掉它的时候。 */}
                        {s.transport === null ? (
                          <span className="text-muted-foreground">—</span>
                        ) : (
                          <Switch
                            data-testid={`extension-switch-${s.name}`}
                            aria-label={t("extensions.row.enableAria", { name: s.name })}
                            checked={shown}
                            onCheckedChange={(v) => void toggle(s.name, v)}
                          />
                        )}
                      </td>
                    </tr>
                    {expanded && (
                      <tr data-testid={`extension-tools-row-${s.name}`}>
                        <td className={cn(CELL, "bg-muted")} colSpan={4}>
                          <div
                            data-testid={`extension-tools-panel-${s.name}`}
                            className="space-y-2"
                          >
                            <h3 className="text-[12px] font-medium text-muted-foreground">
                              {t("extensions.tools.heading")}
                            </h3>
                            <ul className="space-y-1">
                              {s.tools.map((tool) => (
                                <li
                                  key={tool.name}
                                  className="flex flex-wrap items-baseline gap-x-2 gap-y-1"
                                >
                                  <span className="font-medium">{tool.name}</span>
                                  <span className="text-muted-foreground">
                                    {tool.summary.trim() || t("extensions.tools.noSummary")}
                                  </span>
                                  <StatusPill
                                    status={`risk-${tool.risk}`}
                                    tone={RISK_TONE[tool.risk] ?? "error"}
                                    label={t(RISK_KEY[tool.risk] ?? "extensions.risk.high")}
                                  />
                                </li>
                              ))}
                            </ul>
                            {/* 配置里列了、连接没提供的那些：不写出来，它们在
                                界面上等于不存在，而模型调用时会撞上。 */}
                            {s.missing.length > 0 && (
                              <p
                                data-testid={`extension-missing-${s.name}`}
                                className="text-[12px] text-warning"
                              >
                                {t("extensions.tools.missing", {
                                  names: s.missing.join("、"),
                                })}
                              </p>
                            )}
                          </div>
                        </td>
                      </tr>
                    )}
                  </React.Fragment>
                );
              })}
            </tbody>
          </table>
        )}
      </div>
    </SettingsPageFrame>
  );
}
