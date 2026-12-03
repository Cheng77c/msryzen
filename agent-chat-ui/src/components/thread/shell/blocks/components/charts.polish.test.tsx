import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import type { ReactNode } from "react";
import { BarChartBlock, LineChartBlock } from "./charts";
import { OptimizationChart } from "../../../sweeps-panel/run/optimization-chart";
import type { TrialRow } from "../../../sweeps-panel/run/run-view";

const captured = vi.hoisted(() => ({
  chart: {} as Record<string, unknown>,
  axes: [] as Record<string, unknown>[],
  series: [] as Record<string, unknown>[],
}));
vi.mock("recharts", () => {
  const Chart = (p: Record<string, unknown> & { children: ReactNode }) => {
    captured.chart = p;
    return <div>{p.children}</div>;
  };
  const Series = (p: Record<string, unknown>) => {
    captured.series.push(p);
    return null;
  };
  const Axis = (p: Record<string, unknown>) => {
    captured.axes.push(p);
    return null;
  };
  return {
    BarChart: Chart,
    LineChart: Chart,
    ComposedChart: Chart,
    Bar: Series,
    Line: Series,
    Scatter: Series,
    ReferenceLine: () => null,
    XAxis: Axis,
    YAxis: Axis,
    ResponsiveContainer: ({ children }: { children: ReactNode }) => (
      <div>{children}</div>
    ),
    CartesianGrid: () => null,
    Tooltip: () => null,
    Legend: () => null,
  };
});
afterEach(() => {
  cleanup();
  captured.axes = [];
  captured.series = [];
});

it("shows an empty state when every series has no observations", () => {
  render(<BarChartBlock series={[{ name: "Pending", points: [] }]} />);
  expect(screen.getByTestId("chart-empty")).toHaveAttribute("role", "status");
});

it("preserves categories and values for series named x or containing a dot", () => {
  render(
    <LineChartBlock
      series={[
        { name: "x", points: [{ x: "Sample A", y: 12483 }] },
        { name: "signal.mean", points: [{ x: "Sample A", y: 0.00003 }] },
      ]}
    />,
  );
  const rows = captured.chart.data as Record<string, unknown>[];
  expect(rows[0].x).toBe("Sample A");
  for (const [i, expected] of [12483, 0.00003].entries()) {
    expect(rows[0][captured.series[i].dataKey as string]).toBe(expected);
  }
});

it("formats large and small values without rounding small measurements to zero", () => {
  render(
    <BarChartBlock
      series={[{ name: "Counts", points: [{ x: "A", y: 12483 }] }]}
    />,
  );
  const format = captured.axes.find((a) => a.tickFormatter)?.tickFormatter as (
    n: number,
  ) => string;
  expect(format(12483)).toBe("12,483");
  expect(format(0.00003)).toMatch(/3.*e-5/);
});

it("does not animate result data and gives each trend a distinct line pattern", () => {
  render(
    <LineChartBlock
      series={[1, 2].map((n) => ({
        name: `Series ${n}`,
        points: [{ x: "A", y: n }],
      }))}
    />,
  );
  expect(captured.series.every((s) => s.isAnimationActive === false)).toBe(
    true,
  );
  expect(captured.series[0].strokeDasharray).not.toBe(
    captured.series[1].strokeDasharray,
  );
});

it("describes loading and unscored search results without an empty plot", () => {
  const view = render(
    <OptimizationChart
      trials={[]}
      trajectory={[]}
      goal={null}
      loading
    />,
  );
  expect(screen.getByRole("status")).toHaveAccessibleName("正在加载图表");
  view.rerender(
    <OptimizationChart
      trials={[
        { role: "baseline", pfm: null, changes: [] } as unknown as TrialRow,
      ]}
      trajectory={[]}
      goal={null}
      loading={false}
    />,
  );
  expect(screen.getByRole("status")).toHaveTextContent(
    "等待本次搜索完成后显示结果。",
  );
});

it("places search history ticks at whole trial positions", () => {
  render(
    <OptimizationChart
      trials={[]}
      trajectory={[30, 38, 45]}
      goal={60}
      loading={false}
    />,
  );
  const ticks = captured.axes.find((a) => a.dataKey === "i")?.ticks as number[];
  expect(ticks).toBeDefined();
  expect(ticks[0]).toBe(1);
  expect(ticks.at(-1)).toBe(3);
  expect(ticks.every((n) => Number.isInteger(n) && n > 0)).toBe(true);
});
