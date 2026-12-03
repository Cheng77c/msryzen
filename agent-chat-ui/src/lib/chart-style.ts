/** Shared presentation for result plots and the search history. */
export const CHART_COLORS = [1, 2, 3, 4, 5].map((n) => `var(--chart-${n})`);
export const CHART_DASHES = [undefined, "6 3", "2 3", "8 3 2 3", "4 2"];
export const CHART_AXIS = { fontSize: 12, fill: "var(--fg-muted)" } as const;
export const CHART_TOOLTIP = {
  background: "var(--popover)",
  color: "var(--popover-foreground)",
  border: "1px solid var(--line-strong)",
  borderRadius: 8,
  fontSize: 12,
} as const;

export function formatChartNumber(value: unknown): string {
  if (typeof value !== "number") return String(value ?? "-");
  if (!Number.isFinite(value)) return "-";
  const absolute = Math.abs(value);
  return new Intl.NumberFormat(
    "en-US",
    absolute !== 0 && (absolute < 0.001 || absolute >= 1e9)
      ? { notation: "scientific", maximumSignificantDigits: 4 }
      : { maximumFractionDigits: 3 },
  )
    .format(value)
    .replace("E", "e");
}
