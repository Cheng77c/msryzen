"use client";

/**
 * Optimization history: one point per scored trial on the selection spectra,
 * the incumbent as a step line, the goal as a dashed rule. Point shape tells
 * which stage's knob the trial moved (circle search, square deconvolution); filled
 * points became the incumbent. Monochrome on purpose: tone is reserved for
 * warnings elsewhere on the page.
 */
import {
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Skeleton } from "@/components/ui/skeleton";
import { useAutosearchT } from "@/i18n/autosearch";
import { useChartsT } from "@/i18n/charts";
import { CHART_AXIS, CHART_COLORS, formatChartNumber } from "@/lib/chart-style";
import { isDeconvTool } from "@/lib/tool-registry/roles";
import { useToolRegistrySnapshot } from "@/lib/tool-registry/useToolRegistry";
import type { TrialRow } from "./run-view";

interface Point {
  i: number;
  /** round the trial belongs to (null: baseline, or a legacy run) */
  cycleId: number | null;
  pfm: number | null;
  best: number | null;
  block: string;
  isDeconv: boolean;
  filled: boolean;
  label: string;
}

function Dot(props: {
  cx?: number;
  cy?: number;
  payload?: Point;
  highlight?: number | null;
}) {
  const { cx, cy, payload, highlight } = props;
  if (cx == null || cy == null || !payload || payload.pfm == null) return null;
  const on = highlight != null && payload.cycleId === highlight;
  const fill = payload.filled ? "var(--foreground)" : "var(--card)";
  const stroke = "var(--foreground)";
  const r = on ? 5 : 3.5;
  const ring = on ? (
    <circle
      cx={cx}
      cy={cy}
      r={9}
      fill="none"
      stroke="var(--line-strong)"
      strokeWidth={1}
    />
  ) : null;
  if (payload.isDeconv) {
    return (
      <g>
        {ring}
        <rect
          x={cx - r}
          y={cy - r}
          width={r * 2}
          height={r * 2}
          fill={fill}
          stroke={stroke}
          strokeWidth={1.5}
        />
      </g>
    );
  }
  return (
    <g>
      {ring}
      <circle
        cx={cx}
        cy={cy}
        r={r}
        fill={fill}
        stroke={stroke}
        strokeWidth={1.5}
      />
    </g>
  );
}

function buildChartPoints(
  trials: TrialRow[],
  trajectory: number[],
  snap: ReturnType<typeof useToolRegistrySnapshot>,
  as: ReturnType<typeof useAutosearchT>,
): { points: Point[]; best: number | null } {
  const scored = trials.filter((t) => t.role !== "verify" && t.role !== "final");
  let best: number | null = null;
  if (scored.length > 0) {
    const points = scored.map((t, i) => {
      if (t.becameIncumbent && t.pfm != null) best = t.pfm;
      const block = t.role === "baseline" ? "baseline" : (t.block ?? t.changes[0]?.tool ?? "search");
      return {
        i: i + 1,
        cycleId: t.role === "baseline" ? null : t.cycleId,
        pfm: t.pfm,
        best,
        block,
        isDeconv: block !== "baseline" && isDeconvTool(block, snap),
        filled: t.becameIncumbent,
        label: t.role === "baseline" ? as("as.chart.baseline") : as("as.cycleN", { id: t.cycleId }),
      };
    });
    return { points, best };
  }
  const points = trajectory.map((v, i) => {
    best = best == null ? v : Math.max(best, v);
    return {
      i: i + 1,
      cycleId: null,
      pfm: v,
      best,
      block: "search",
      isDeconv: false,
      filled: v === best,
      label: `${i + 1}`,
    };
  });
  return { points, best };
}

export function OptimizationChart({
  trials,
  trajectory,
  goal,
  loading,
  highlight = null,
  onHover,
  onPick,
}: {
  trials: TrialRow[];
  /** legacy runs without a ledger: per-search counts */
  trajectory: number[];
  goal: number | null;
  loading: boolean;
  /** round to emphasise (hovered or selected in the list) */
  highlight?: number | null;
  onHover?: (cycleId: number | null) => void;
  onPick?: (cycleId: number) => void;
}) {
  const as = useAutosearchT();
  const t = useChartsT();
  const snap = useToolRegistrySnapshot();
  const { points, best } = buildChartPoints(trials, trajectory, snap, as);

  if (loading && points.length === 0)
    return (
      <Skeleton
        className="h-full w-full"
        role="status"
        aria-label={t("loading")}
        data-testid="chart-loading"
      />
    );
  if (!points.some((p) => p.pfm != null)) {
    return (
      <div
        role="status"
        className="text-fg-muted flex h-full flex-col items-center justify-center gap-1 text-[12px]"
      >
        <span>{as("as.chart.empty")}</span>
        {points.length > 0 && <span>{t("pending")}</span>}
      </div>
    );
  }
  const max = Math.max(...points.map((p) => p.pfm ?? 0), goal ?? 0);
  const tickStep = Math.max(1, Math.ceil((points.length - 1) / 5));
  const trialTicks = points
    .filter((_, index) => index % tickStep === 0 || index === points.length - 1)
    .map((p) => p.i);

  return (
    <div
      className="flex h-full min-h-0 flex-col"
      role="group"
      aria-label={t("history")}
    >
      <div className="text-fg-muted mb-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs">
        <span>{t("result")}</span>
        <span className="ml-auto">○ {t("searchParams")}</span>
        <span>□ {t("deconvParams")}</span>
        <span>
          {t("best")} {formatChartNumber(best)}
        </span>
        {goal != null && (
          <span>{as("as.chart.goal", { value: formatChartNumber(goal) })}</span>
        )}
      </div>
      <div className="min-h-0 flex-1">
        <ResponsiveContainer
          width="100%"
          height="100%"
        >
          <ComposedChart
            data={points}
            margin={{ top: 8, right: 16, left: 4, bottom: 0 }}
            accessibilityLayer
            onMouseMove={(st) => {
              const p = (st?.activePayload?.[0]?.payload ??
                null) as Point | null;
              onHover?.(p?.cycleId ?? null);
            }}
            onMouseLeave={() => onHover?.(null)}
            onClick={(st) => {
              const p = (st?.activePayload?.[0]?.payload ??
                null) as Point | null;
              if (p?.cycleId != null) onPick?.(p.cycleId);
            }}
            style={{ cursor: onPick ? "pointer" : undefined }}
          >
            <XAxis
              dataKey="i"
              type="number"
            ticks={trialTicks}
              domain={[0.5, points.length + 0.5]}
              allowDecimals={false}
              tick={CHART_AXIS}
              tickLine={false}
              tickMargin={8}
              minTickGap={24}
              height={28}
              axisLine={{ stroke: "var(--line)" }}
            />
            <YAxis
              tick={CHART_AXIS}
              tickFormatter={formatChartNumber}
              allowDecimals={false}
              tickLine={false}
              axisLine={false}
              width={64}
              domain={[0, Math.max(10, Math.ceil((max * 1.1) / 10) * 10)]}
            />
            {goal != null && (
              <ReferenceLine
                y={goal}
                stroke="var(--fg-subtle)"
                strokeDasharray="4 4"
              />
            )}
            <Line
              type="stepAfter"
              dataKey="best"
              stroke={CHART_COLORS[0]}
              strokeWidth={1.5}
              dot={false}
              isAnimationActive={false}
              connectNulls
            />
            <Scatter
              dataKey="pfm"
              shape={<Dot highlight={highlight} />}
              isAnimationActive={false}
            />
            <Tooltip
              cursor={{ stroke: "var(--line)" }}
              content={({ active, payload }) => {
                const p =
                  active && (payload?.[0]?.payload as Point | undefined);
                if (!p) return null;
                return (
                  <div className="border-line bg-card text-foreground rounded-lg border px-2.5 py-1.5 text-[12px] shadow-sm">
                    <div className="text-fg-muted">{p.label}</div>
                    <div className="font-mono tabular-nums">
                      {formatChartNumber(p.pfm)}
                    </div>
                  </div>
                );
              }}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
      <p className="text-fg-muted mt-1 text-center text-xs">{t("trial")}</p>
    </div>
  );
}
