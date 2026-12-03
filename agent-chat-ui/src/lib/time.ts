// 界面里的时间一律按北京时间（Asia/Shanghai，UTC+8）显示，不随浏览器或系统时区变化。
// 后端存的是 UTC（带 Z 的 ISO 字符串或 unix 秒），只在显示这一层换算。

export const DISPLAY_TIME_ZONE = "Asia/Shanghai";

type Input = string | number | Date | null | undefined;

const PARTS = new Intl.DateTimeFormat("en-CA", {
  timeZone: DISPLAY_TIME_ZONE,
  year: "numeric",
  month: "2-digit",
  day: "2-digit",
  hour: "2-digit",
  minute: "2-digit",
  second: "2-digit",
  hourCycle: "h23",
});

function toDate(input: Input): Date | null {
  if (input == null || input === "") return null;
  const d = input instanceof Date ? input : new Date(input);
  return Number.isNaN(d.getTime()) ? null : d;
}

function parts(d: Date) {
  const out: Record<string, string> = {};
  for (const p of PARTS.formatToParts(d)) out[p.type] = p.value;
  return out as Record<"year" | "month" | "day" | "hour" | "minute" | "second", string>;
}

/** unix 秒 → Date（后端有的字段是秒，不是毫秒）。 */
export function fromUnixSeconds(seconds: number | null | undefined): Date | null {
  return seconds ? toDate(seconds * 1000) : null;
}

/** `2026-10-02 15:30`；无效输入返回 null。 */
export function formatMinute(input: Input): string | null {
  const d = toDate(input);
  if (!d) return null;
  const p = parts(d);
  return `${p.year}-${p.month}-${p.day} ${p.hour}:${p.minute}`;
}

/** `2026-10-02 15:30:12`。 */
export function formatSecond(input: Input): string | null {
  const d = toDate(input);
  if (!d) return null;
  const p = parts(d);
  return `${p.year}-${p.month}-${p.day} ${p.hour}:${p.minute}:${p.second}`;
}

/** `15:30:12`。 */
export function formatClock(input: Input): string | null {
  const d = toDate(input);
  if (!d) return null;
  const p = parts(d);
  return `${p.hour}:${p.minute}:${p.second}`;
}

/** 当天只显示时分秒，其他日子带上月日：`10-01 15:30:12`（今天与"当天"都按北京时间算）。 */
export function formatSmart(input: Input, now: Date = new Date()): string | null {
  const d = toDate(input);
  if (!d) return null;
  const p = parts(d);
  const n = parts(now);
  const clock = `${p.hour}:${p.minute}:${p.second}`;
  return p.year === n.year && p.month === n.month && p.day === n.day
    ? clock
    : `${p.month}-${p.day} ${clock}`;
}
