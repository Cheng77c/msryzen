"use client";

/**
 * 输入框工具行里的上下文用量表：一行「上下文 80k / 100k · 缓存 30%」加一条细进度条，
 * 点开看压缩阈值、缓存命中、累计用量与历史压缩情况。状态用文字说清，不单靠颜色。
 */
import { useMemo, useState } from "react";

import { useT } from "@/i18n";
import { useModelsT } from "@/i18n/models";
import { formatPercent, formatTokens, summarizeTokenUsage } from "@/lib/token-usage";
import { liveSinceDigest } from "@/lib/thread-digest";
import { cn } from "@/lib/utils";
import { useStreamContext } from "@/providers/Stream";

const NEAR_RATIO = 0.8;

export function TokenMeter(_props: { threadId?: string | null } = {}) {
  const t = useT();
  const mt = useModelsT();
  const stream = useStreamContext();
  const [open, setOpen] = useState(false);
  const messages = stream.messages;
  const values = stream.values;
  const digest = stream.threadDigest ?? null;
  // When digest is present, count live tail on top of digest totals.
  const s = useMemo(
    () =>
      digest
        ? summarizeTokenUsage(
            liveSinceDigest(digest, messages),
            values,
            digest.token,
          )
        : summarizeTokenUsage(messages, values),
    [digest, messages, values],
  );
  if (!s.latest) return null;

  const state = s.fillRatio >= 1 ? "over" : s.fillRatio >= NEAR_RATIO ? "near" : "ok";
  const tone = {
    ok: { bar: "bg-[#3f7d54]", text: "text-fg-subtle" },
    near: { bar: "bg-[#a8761f]", text: "text-[#a8761f]" },
    over: { bar: "bg-[#b53333]", text: "text-[#b53333]" },
  }[state];
  const stateText = t(`tokenMeter.state.${state}` as const);
  const row = (label: string, value: string) => (
    <div className="flex justify-between gap-4">
      <dt className="text-fg-subtle">{label}</dt>
      <dd className="tabular-nums">{value}</dd>
    </div>
  );

  return (
    <div data-testid="token-meter" data-state={state} className="relative min-w-0">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        aria-label={t("tokenMeter.aria")}
        title={stateText}
        className="flex min-w-0 flex-col gap-0.5 rounded px-1.5 py-0.5 text-left text-[11.5px] hover:bg-hover focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
      >
        <span className={cn("truncate tabular-nums", tone.text)}>
          {t("tokenMeter.label", {
            used: formatTokens(s.contextTokens),
            limit: formatTokens(s.triggerTokens),
          })}
          {" · "}
          {s.cacheSupported === false
            ? mt("cacheUnsupported")
            : t("tokenMeter.cache", { rate: formatPercent(s.cacheHitRecent) })}
          {state !== "ok" && ` · ${stateText}`}
        </span>
        <span aria-hidden className="h-[3px] w-full overflow-hidden rounded-full bg-line">
          <span
            data-testid="token-meter-fill"
            className={cn("block h-full rounded-full", tone.bar)}
            style={{ width: `${Math.min(100, Math.round(s.fillRatio * 100))}%` }}
          />
        </span>
      </button>
      {open && (
        <dl
          data-testid="token-meter-detail"
          className="absolute bottom-full left-0 z-20 mb-2 w-72 space-y-1 rounded-lg border border-line bg-popover p-3 text-[12px] leading-[1.5] text-popover-foreground shadow-[0_8px_24px_rgba(0,0,0,0.12)]"
        >
          {row(t("tokenMeter.context"), `${formatTokens(s.contextTokens)} (${stateText})`)}
          {s.contextWindow !== null &&
            row(t("tokenMeter.window"), formatTokens(s.contextWindow))}
          {row(t("tokenMeter.trigger"), formatTokens(s.triggerTokens))}
          {row(t("tokenMeter.target"), formatTokens(s.targetTokens))}
          {row(
            t("tokenMeter.cacheLatest"),
            s.cacheSupported === false
              ? mt("cacheUnsupportedValue")
              : formatPercent(s.cacheHitLatest),
          )}
          {row(
            t("tokenMeter.cacheRecent", { n: 20 }),
            s.cacheSupported === false
              ? mt("cacheUnsupportedValue")
              : formatPercent(s.cacheHitRecent),
          )}
          {row(t("tokenMeter.totalInput"), formatTokens(s.totals.input))}
          {row(t("tokenMeter.totalCached"), formatTokens(s.totals.cached))}
          {row(t("tokenMeter.totalOutput"), formatTokens(s.totals.output))}
          {row(t("tokenMeter.calls"), String(s.totals.calls))}
          <p className="pt-1 text-[11.5px] text-fg-subtle">
            {s.compacted
              ? t("tokenMeter.compressed", { count: s.summarizedMessages })
              : t("tokenMeter.notCompressed")}
          </p>
        </dl>
      )}
    </div>
  );
}
