"use client";

/**
 * 组件目录里的排版类组件：名值对、指标卡、并排对照、提示块。
 *
 * 三条共同纪律：
 *  * 颜色只走 token（`--chart-*` / `--muted-foreground` / `--destructive`），
 *    不写十六进制；深色主题已裁定取消（D97），所以一条 `dark:` 都没有。
 *  * **状态不只靠颜色**：每个带语义的块同时给图标与文字标签，色盲用户与灰度
 *    截图里都读得出来。
 *  * 数据来自 agent，一律当不可信：数字按 `toLocaleString` 显示，长文本截断靠
 *    CSS 而不是截字符串（截了就没法复制全）。
 */
import {
  AlertTriangle,
  CheckCircle2,
  Info,
  XCircle,
  type LucideIcon,
} from "lucide-react";

import { useM10bT, type M10bKey } from "@/i18n/m10b";
import { cn } from "@/lib/utils";

import type {
  CalloutProps,
  ComparisonProps,
  KeyValuesProps,
  MetricGridProps,
  BlockIntent,
} from "../catalog";

/** 数字按本地习惯分节；非数字原样显示（agent 会传 "12,483" 这样的串）。 */
export function formatValue(value: string | number): string {
  return typeof value === "number" ? value.toLocaleString() : value;
}

const INTENT_META: Record<
  BlockIntent,
  { icon: LucideIcon; labelKey: M10bKey; tone: string; surface: string }
> = {
  info: {
    icon: Info,
    labelKey: "block.intent.info",
    tone: "text-muted-foreground",
    surface: "border-border bg-muted/40",
  },
  warn: {
    icon: AlertTriangle,
    labelKey: "block.intent.warn",
    tone: "text-[var(--coral)]",
    surface: "border-[var(--coral)]/40 bg-[var(--coral)]/5",
  },
  error: {
    icon: XCircle,
    labelKey: "block.intent.error",
    tone: "text-destructive",
    surface: "border-destructive/40 bg-destructive/5",
  },
  success: {
    icon: CheckCircle2,
    labelKey: "block.intent.success",
    tone: "text-[var(--chart-1)]",
    surface: "border-[var(--chart-1)]/40 bg-[var(--chart-1)]/5",
  },
};

export function CalloutBlock({ intent, title, body }: CalloutProps) {
  const t = useM10bT();
  const meta = INTENT_META[intent] ?? INTENT_META.info;
  const Icon = meta.icon;
  return (
    <div
      data-testid="block-callout"
      data-intent={intent}
      className={cn("rounded-lg border p-3", meta.surface)}
    >
      <div className="flex items-center gap-1.5">
        <Icon
          className={cn("size-4 shrink-0", meta.tone)}
          aria-hidden
        />
        {/* 语义既给图标也给文字：只有颜色的状态在灰度下读不出来。 */}
        <span className={cn("text-[11px] font-semibold", meta.tone)}>
          {t(meta.labelKey)}
        </span>
        <span className="text-foreground text-sm font-medium">{title}</span>
      </div>
      {body ? (
        <p className="text-muted-foreground mt-1.5 text-sm whitespace-pre-wrap">
          {body}
        </p>
      ) : null}
    </div>
  );
}

export function KeyValuesBlock({ items }: KeyValuesProps) {
  return (
    <dl
      data-testid="block-key-values"
      className="divide-border divide-y rounded-lg border"
    >
      {items.map((item, idx) => (
        <div
          key={`${item.label}-${idx}`}
          className="flex items-baseline justify-between gap-4 px-3 py-2"
        >
          <dt className="text-muted-foreground min-w-0 text-xs">
            {item.label}
            {item.hint ? (
              <span className="ml-1 opacity-70">({item.hint})</span>
            ) : null}
          </dt>
          <dd className="text-foreground text-sm font-medium tabular-nums break-all">
            {formatValue(item.value)}
          </dd>
        </div>
      ))}
    </dl>
  );
}

export function MetricGridBlock({ metrics }: MetricGridProps) {
  return (
    <div
      data-testid="block-metric-grid"
      className="grid grid-cols-[repeat(auto-fit,minmax(9rem,1fr))] gap-2"
    >
      {metrics.map((metric, idx) => {
        const meta = metric.intent ? INTENT_META[metric.intent] : null;
        return (
          <div
            key={`${metric.label}-${idx}`}
            className="bg-card rounded-lg border px-3 py-2"
          >
            <div className="text-muted-foreground truncate text-[11px]">
              {metric.label}
            </div>
            <div className="text-foreground mt-0.5 text-lg leading-tight font-semibold tabular-nums">
              {formatValue(metric.value)}
              {metric.unit ? (
                <span className="text-muted-foreground ml-1 text-xs font-normal">
                  {metric.unit}
                </span>
              ) : null}
            </div>
            {metric.delta ? (
              <div
                className={cn(
                  "mt-0.5 flex items-center gap-1 text-[11px]",
                  meta?.tone ?? "text-muted-foreground",
                )}
              >
                {meta ? (
                  <meta.icon
                    className="size-3 shrink-0"
                    aria-hidden
                  />
                ) : null}
                <span className="tabular-nums">{metric.delta}</span>
              </div>
            ) : null}
          </div>
        );
      })}
    </div>
  );
}

export function ComparisonBlock({ left, right }: ComparisonProps) {
  return (
    <div
      data-testid="block-comparison"
      className="grid gap-2 sm:grid-cols-2"
    >
      {[left, right].map((side, idx) => (
        <div
          key={idx}
          className="bg-card rounded-lg border p-3"
        >
          <div className="text-foreground mb-1.5 text-xs font-semibold">
            {side.title}
          </div>
          <dl className="space-y-1">
            {side.items.map((item, i) => (
              <div
                key={`${item.label}-${i}`}
                className="flex items-baseline justify-between gap-3"
              >
                <dt className="text-muted-foreground text-[11px]">
                  {item.label}
                </dt>
                <dd className="text-foreground text-xs font-medium tabular-nums break-all">
                  {formatValue(item.value)}
                </dd>
              </div>
            ))}
          </dl>
        </div>
      ))}
    </div>
  );
}
