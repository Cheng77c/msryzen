"use client";

/**
 * 图表类组件：分类对比与趋势。两者数据形状相同（`series[].points[]`），只有
 * 几何形不同，所以共用一个骨架。
 *
 * 配色走 `--chart-1..5` 五个 token 循环；**系列区分不只靠颜色**——图例给名字，
 * tooltip 也给名字，灰度打印下仍读得出是哪一条。
 */
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import type { ChartProps } from "../catalog";
import { useChartsT } from "@/i18n/charts";
import {
  CHART_AXIS,
  CHART_COLORS,
  CHART_DASHES,
  CHART_TOOLTIP,
  formatChartNumber,
} from "@/lib/chart-style";

/**
 * recharts 要的是「一行一个 x、每个系列一列」的宽表，而 agent 给的是按系列分组
 * 的长表。这里做一次转置，x 的顺序按**首次出现**排，不排序——分类轴上
 * "低 / 中 / 高" 被按字典序重排过一次，读起来完全变了意思。
 */
function toWideRows(
  series: ChartProps["series"],
): Array<Record<string, unknown>> {
  const byX = new Map<string, Record<string, unknown>>();
  for (const [index, s] of series.entries()) {
    for (const point of s.points) {
      const key = String(point.x);
      const row = byX.get(key) ?? { x: point.x };
      row[`series${index}`] = point.y;
      byX.set(key, row);
    }
  }
  return [...byX.values()];
}

function ChartFrame({
  series,
  x_label,
  y_label,
  kind,
  testId,
}: ChartProps & { kind: "bar" | "line"; testId: string }) {
  const rows = toWideRows(series);
  const Chart = kind === "bar" ? BarChart : LineChart;
  const t = useChartsT();

  if (rows.length === 0) {
    return (
      <div
        data-testid="chart-empty"
        role="status"
        className="border-line bg-card flex min-h-48 flex-col items-center justify-center gap-2 rounded-lg border px-6 py-8 text-center"
      >
        <p className="text-foreground text-sm font-medium">{t("empty")}</p>
        <p className="text-fg-muted text-xs">{t("emptyHint")}</p>
      </div>
    );
  }

  return (
    <figure
      data-testid={testId}
      aria-label={t(kind === "bar" ? "bar" : "line")}
      className="border-line bg-card m-0 min-w-0 rounded-lg border p-3"
    >
      {y_label && (
        <figcaption className="text-fg-muted mb-2 text-xs font-medium break-words">
          {y_label}
        </figcaption>
      )}
      <div
        // 高度写死是因为 ResponsiveContainer 只解决宽度：父容器是弹性列，
        // 百分比高度会塌成 0，图表渲染出来是空的。
        style={{ height: 248 }}
      >
        <ResponsiveContainer
          width="100%"
          height="100%"
        >
          <Chart
            data={rows}
            margin={{ top: 8, right: 16, left: 0, bottom: 8 }}
            accessibilityLayer
          >
            <CartesianGrid
              strokeDasharray="3 3"
              stroke="var(--border)"
              vertical={false}
            />
            <XAxis
              dataKey="x"
              tick={CHART_AXIS}
              stroke="var(--border)"
              tickLine={false}
              tickMargin={10}
              height={40}
              minTickGap={24}
            />
            <YAxis
              tick={CHART_AXIS}
              stroke="var(--border)"
              tickLine={false}
              axisLine={false}
              width={72}
              tickFormatter={formatChartNumber}
            />
            <Tooltip
              contentStyle={CHART_TOOLTIP}
              labelStyle={{ color: "var(--foreground)" }}
              itemStyle={{ color: "var(--foreground)" }}
              formatter={formatChartNumber}
            />
            {/* 图例始终显示：系列之间靠名字区分，不只靠颜色。 */}
            <Legend
              formatter={(value) => (
                <span className="text-foreground">{value}</span>
              )}
              wrapperStyle={{
                fontSize: 12,
                paddingTop: 8,
                color: "var(--foreground)",
                overflowWrap: "anywhere",
              }}
            />
            {series.map((s, idx) =>
              kind === "bar" ? (
                <Bar
                  key={`series${idx}`}
                  name={s.name}
                  dataKey={`series${idx}`}
                  fill={CHART_COLORS[idx % CHART_COLORS.length]}
                  isAnimationActive={false}
                />
              ) : (
                <Line
                  key={`series${idx}`}
                  type="monotone"
                  name={s.name}
                  dataKey={`series${idx}`}
                  stroke={CHART_COLORS[idx % CHART_COLORS.length]}
                  strokeDasharray={CHART_DASHES[idx % CHART_DASHES.length]}
                  strokeWidth={2}
                  dot={{ r: 3 }}
                  isAnimationActive={false}
                />
              ),
            )}
          </Chart>
        </ResponsiveContainer>
      </div>
      {x_label && (
        <p className="text-fg-muted mt-1 text-center text-xs break-words">
          {x_label}
        </p>
      )}
    </figure>
  );
}

export function BarChartBlock(props: ChartProps) {
  return (
    <ChartFrame
      {...props}
      kind="bar"
      testId="block-bar-chart"
    />
  );
}

export function LineChartBlock(props: ChartProps) {
  return (
    <ChartFrame
      {...props}
      kind="line"
      testId="block-line-chart"
    />
  );
}
