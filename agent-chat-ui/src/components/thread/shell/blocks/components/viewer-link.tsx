"use client";

/**
 * D57：viz-b 的可视化结果卡片。
 *
 * 形状照 `service/viewer_client.py:views_for()` 的实际产出核过：
 * `{id, title, url, partial?}`，外层还带 `name` / `counts`（见同文件
 * `summarize()`）。`PARTIAL` 的视图后端已经会带 `partial: true`，这里把它显出来
 * ——「能打开但数据不全」与「能打开」是两件事，不说清楚用户会把缺的那半当成
 * 结果本身。
 *
 * 链接一律 `target="_blank"` + `rel="noreferrer"`：viewer 是另一个源，且 URL
 * 来自 agent，不能让它拿到 `window.opener`。
 */
import { ExternalLink } from "lucide-react";

import { useT } from "@/i18n";
import { useM10bT } from "@/i18n/m10b";
import { useEngineReady } from "@/lib/engine-ready";

import type { ViewerLinkProps } from "../catalog";
import { formatValue } from "./primitives";

/** 只放行 http(s)。`javascript:` 这类协议进不到 `href` 里。 */
function safeUrl(url: string): string | null {
  try {
    const parsed = new URL(url);
    return parsed.protocol === "http:" || parsed.protocol === "https:"
      ? parsed.toString()
      : null;
  } catch {
    return null;
  }
}

export function ViewerLinkBlock({ name, url, views, counts }: ViewerLinkProps) {
  const t = useM10bT();
  const tEngine = useT();
  // 桌面版界面优先启动：查看器还在后台启动时不给链接（点开只会是打不开的页面），就绪后自动出现
  const starting = !useEngineReady().viewerReady;
  const datasetUrl = url ? safeUrl(url) : null;
  const openable = (views ?? []).filter((view) => safeUrl(view.url) !== null);

  if (!datasetUrl && openable.length === 0) {
    return (
      <p
        data-testid="block-viewer-link"
        className="text-muted-foreground rounded-lg border px-3 py-2 text-xs"
      >
        {t("block.viewerFallback")}
      </p>
    );
  }

  return (
    <div
      data-testid="block-viewer-link"
      className="bg-card rounded-lg border p-3"
    >
      <div className="flex items-baseline justify-between gap-3">
        <span className="text-foreground truncate text-sm font-medium">
          {name || t("block.openViewer")}
        </span>
        {starting ? (
          <span role="status" data-testid="viewer-starting" className="text-muted-foreground shrink-0 text-xs">
            {tEngine("engine.viewerStarting")}
          </span>
        ) : datasetUrl ? (
          <a
            href={datasetUrl}
            target="_blank"
            rel="noreferrer"
            className="text-[var(--brand)] inline-flex shrink-0 items-center gap-1 text-xs underline-offset-2 hover:underline"
          >
            {t("block.openViewer")}
            <ExternalLink
              className="size-3"
              aria-hidden
            />
          </a>
        ) : null}
      </div>

      {counts && Object.keys(counts).length > 0 ? (
        <dl className="text-muted-foreground mt-1.5 flex flex-wrap gap-x-4 gap-y-0.5 text-[11px]">
          {Object.entries(counts).map(([label, value]) => (
            <div
              key={label}
              className="flex gap-1"
            >
              <dt>{label}</dt>
              <dd className="text-foreground tabular-nums">
                {formatValue(value)}
              </dd>
            </div>
          ))}
        </dl>
      ) : null}

      {openable.length > 0 && !starting ? (
        <ul className="mt-2 flex flex-wrap gap-1.5">
          {openable.map((view) => (
            <li key={view.id}>
              <a
                href={safeUrl(view.url) as string}
                target="_blank"
                rel="noreferrer"
                className="border-border hover:bg-muted inline-flex items-center gap-1 rounded-md border px-2 py-1 text-[11px] transition-colors"
              >
                {view.title || view.id}
                {/* 「数据不全」给文字而不是一个灰点——灰点没人看得懂。 */}
                {view.partial ? (
                  <span className="text-muted-foreground">·</span>
                ) : null}
                {view.partial ? (
                  <span className="text-[var(--coral)]">
                    {t("block.intent.warn")}
                  </span>
                ) : null}
              </a>
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}
