import { describe, expect, it } from "vitest";

import { formatClock, formatMinute, formatSecond, formatSmart, fromUnixSeconds } from "./time";

describe("北京时间显示", () => {
  it("UTC 换算成 UTC+8，不随运行环境时区变化", () => {
    expect(formatMinute("2026-10-02T07:30:12Z")).toBe("2026-10-02 15:30");
    expect(formatSecond("2026-10-02T07:30:12Z")).toBe("2026-10-02 15:30:12");
    expect(formatClock("2026-10-02T07:30:12Z")).toBe("15:30:12");
  });

  it("跨日：UTC 晚上 20 点是北京次日凌晨 4 点，午夜显示 00 而不是 24", () => {
    expect(formatMinute("2026-10-01T20:05:00Z")).toBe("2026-10-02 04:05");
    expect(formatClock("2026-10-01T16:00:00Z")).toBe("00:00:00");
  });

  it("unix 秒与毫秒时间戳", () => {
    expect(formatMinute(fromUnixSeconds(1790926212))).toBe("2026-10-02 15:30");
    expect(formatMinute(1790926212000)).toBe("2026-10-02 15:30");
  });

  it("无效输入返回 null", () => {
    expect(formatMinute(null)).toBeNull();
    expect(formatMinute("")).toBeNull();
    expect(formatMinute("not a date")).toBeNull();
    expect(fromUnixSeconds(0)).toBeNull();
  });

  it("formatSmart：北京时间的当天只显示时分秒，其他日子带月日", () => {
    const now = new Date("2026-10-02T07:30:00Z"); // 北京 10-02 15:30
    expect(formatSmart("2026-10-02T01:00:00Z", now)).toBe("09:00:00");
    expect(formatSmart("2026-10-01T07:00:00Z", now)).toBe("10-01 15:00:00");
    // UTC 还是 10-01 晚上，北京已经是 10-02 凌晨：算当天
    expect(formatSmart("2026-10-01T17:00:00Z", now)).toBe("01:00:00");
  });
});
