import { describe, expect, it } from "vitest";

import { activityDictionaries } from "@/i18n/activity";
import {
  activityEvents,
  activityPollDelay,
  backoffDelay,
  badgeCounts,
  computeClockOffsetMs,
  computeFocusAction,
  countRunningAutosearch,
  countRunningJobs,
  DEFAULT_NOTIFY,
  deriveThreadRunState,
  hasJobStatusTransition,
  loadNotify,
  mergeActivity,
  needsBackgroundPolling,
  pageTitle,
  reconcileRead,
  rowState,
  SHELL_DEFAULT_NOTIFY,
  shortTitle,
  titleWithUnread,
} from "./thread-activity";

const T0 = "2026-10-02T01:00:00.000000Z";
const T1 = "2026-10-02T02:00:00.000000Z";
const T2 = "2026-10-02T03:00:00.000000Z";

describe("mergeActivity", () => {
  it("全量快照直接替换，已不存在的对话消失", () => {
    expect(mergeActivity({ gone: { done_at: T0 } }, { a: { status: "busy" } }, true)).toEqual({ a: { status: "busy" } });
  });

  it("增量里没出现的对话：运行计数与 busy/待批准清掉，出错与结束事实保留", () => {
    const prev = {
      a: { status: "busy" as const, jobs: 2, done_at: T0 },
      b: { status: "error" as const, done_at: T0, jobs_last: "FAILED" },
      c: { status: "interrupted" as const },
    };
    expect(mergeActivity(prev, {}, false)).toEqual({
      a: { done_at: T0 },
      b: { status: "error", done_at: T0, jobs_last: "FAILED" },
      c: {},
    });
  });
});

describe("rowState", () => {
  it("优先级：待批准 > 运行中 > 出错 > 有新结果", () => {
    expect(rowState({ status: "interrupted", jobs: 1 }, T0)).toBe("approval");
    expect(rowState({ autosearch: 1, done_at: T2 }, T0)).toBe("running");
    expect(rowState({ status: "error", done_at: T2 }, T0)).toBe("error");
    expect(rowState({ done_at: T2 }, T1)).toBe("unread");
    expect(rowState({ done_at: T0 }, T1)).toBe("idle");
    // 没有已读记录不算未读（由 reconcileRead 先打基线）
    expect(rowState({ done_at: T2 }, undefined)).toBe("idle");
  });

  it("prefers authoritative state field when present", () => {
    expect(rowState({ state: "waiting_approval", status: "busy", jobs: 1 }, T0)).toBe("approval");
    expect(rowState({ state: "running" }, T0)).toBe("running");
    expect(rowState({ state: "waiting_background" }, T0)).toBe("running");
    expect(rowState({ state: "ended", status: "error", done_at: T2 }, T0)).toBe("error");
    expect(rowState({ state: "ended", done_at: T2 }, T1)).toBe("unread");
    expect(rowState({ state: "ended", done_at: T0 }, T1)).toBe("idle");
  });
});

describe("activityEvents", () => {
  it("首次出现的对话只作基线，不出事件", () => {
    expect(activityEvents({}, { a: { done_at: T1 } })).toEqual([]);
  });

  it("智能体运行结束 / 出错 / 转入待批准", () => {
    const prev = { a: { status: "busy" as const }, b: { status: "busy" as const }, c: { status: "busy" as const } };
    const next = { a: { done_at: T1 }, b: { status: "error" as const }, c: { status: "interrupted" as const } };
    expect(activityEvents(prev, next)).toEqual([
      { threadId: "a", kind: "done" },
      { threadId: "b", kind: "error" },
      { threadId: "c", kind: "approval" },
    ]);
  });

  it("作业跑完：最后一个失败算出错", () => {
    expect(activityEvents({ a: { jobs: 1 } }, { a: { jobs_last: "FAILED" } })).toEqual([{ threadId: "a", kind: "error" }]);
    expect(activityEvents({ a: { jobs: 2 } }, { a: { jobs: 1 } })).toEqual([]);
  });

  it("AutoSearch 结束：完成或中断", () => {
    expect(activityEvents({ a: { autosearch: 1 } }, { a: { autosearch_last: "COMPLETED" } })).toEqual([
      { threadId: "a", kind: "autosearchDone" },
    ]);
    expect(activityEvents({ a: { autosearch: 2 } }, { a: { autosearch: 1, autosearch_last: "INTERRUPTED" } })).toEqual([
      { threadId: "a", kind: "autosearchInterrupted" },
    ]);
  });

  it("同一对话一轮里多种变化合成一条，取最需要处理的", () => {
    const prev = { a: { status: "busy" as const, autosearch: 1 } };
    const next = { a: { status: "interrupted" as const, autosearch_last: "COMPLETED" } };
    expect(activityEvents(prev, next)).toEqual([{ threadId: "a", kind: "approval" }]);
  });

  it("仍在待批准不重复出事件", () => {
    expect(activityEvents({ a: { status: "interrupted" } }, { a: { status: "interrupted" } })).toEqual([]);
  });

  it("recognizes authoritative state transitions", () => {
    const prev = {
      a: { state: "running" as const },
      b: { state: "waiting_background" as const },
      c: { state: "running" as const },
    };
    const next = {
      a: { state: "ended" as const, done_at: T1 },
      b: { state: "waiting_approval" as const },
      c: { state: "ended" as const, status: "error" as const, done_at: T1 },
    };
    expect(activityEvents(prev, next)).toEqual([
      { threadId: "a", kind: "done" },
      { threadId: "b", kind: "approval" },
      { threadId: "c", kind: "error" },
    ]);
  });
});

describe("reconcileRead", () => {
  it("没记过的对话以结束时间为基线；在跑的以服务器当前时间为基线", () => {
    const out = reconcileRead({}, { a: { done_at: T0 }, b: { status: "busy" } }, false, T1);
    expect(out).toEqual({ a: T0, b: T1 });
  });

  it("已有记录不动；没变化时返回同一对象", () => {
    const read = { a: T0 };
    expect(reconcileRead(read, { a: { done_at: T2 } }, false, T2)).toBe(read);
  });

  it("全量快照里已不存在的对话清掉记录，增量不清", () => {
    expect(reconcileRead({ a: T0, gone: T0 }, { a: {} }, true, T1)).toEqual({ a: T0 });
    expect(reconcileRead({ a: T0, gone: T0 }, { a: {} }, false, T1)).toEqual({ a: T0, gone: T0 });
  });
});

describe("activityPollDelay and backoffDelay", () => {
  it("uses 3s whenever waitingBackground is active (visible or hidden) and 30s when hidden idle", () => {
    expect(activityPollDelay({ visible: true, waitingBackground: true })).toBe(3_000);
    expect(activityPollDelay({ visible: true, waitingBackground: false })).toBe(15_000);
    expect(activityPollDelay({ visible: false, waitingBackground: true })).toBe(3_000);
    expect(activityPollDelay({ visible: false, waitingBackground: false })).toBe(30_000);
    expect(backoffDelay(0, () => 1)).toBe(3_000);
    expect(backoffDelay(1, () => 1)).toBe(6_000);
    expect(backoffDelay(10, () => 1)).toBe(60_000);
    expect(backoffDelay(1, () => 0)).toBe(3_000);
    expect(backoffDelay(1, () => 0.5)).toBe(4_500);
  });

  it("produces equal-jitter values in [0.5, 1.0] * cap when rng is omitted", () => {
    const seen = new Set(Array.from({ length: 50 }, () => backoffDelay(1)));
    for (const d of seen) expect(d >= 3_000 && d <= 6_000).toBe(true);
    expect(seen.size).toBeGreaterThan(1);
  });
});

describe("focus helpers", () => {
  it("derives ThreadRunState and passes through all segment.exit values verbatim", () => {
    expect(deriveThreadRunState(null)).toEqual({
      state: "ended",
      exit: null,
      exitCode: null,
      jobs: [],
      wakePending: false,
    });
    for (const exitVal of ["normal", "cancelled", "error", "stopped", "waiting_user", "limit", null]) {
      expect(
        deriveThreadRunState({
          thread_id: "t1",
          state: "ended",
          segment: { run_id: "r1", kind: "user", exit: exitVal, exit_code: null, started_at: T0, ended_at: T1 },
          active_run: null,
          jobs: [{ id: "j1", kind: "workflow", state: "RUNNING" }],
          wake: { pending: true },
        }).exit,
      ).toBe(exitVal);
    }
    expect(
      deriveThreadRunState({
        thread_id: "t1",
        state: "waiting_background",
        segment: { run_id: "r1", kind: "user", exit: "cancelled", exit_code: "CANCELLED", started_at: T0, ended_at: T1 },
        active_run: null,
        jobs: [{ id: "j1", kind: "workflow", state: "RUNNING" }],
        wake: { pending: true },
      }),
    ).toEqual({
      state: "waiting_background",
      exit: "cancelled",
      exitCode: "CANCELLED",
      jobs: [{ id: "j1", kind: "workflow", state: "RUNNING" }],
      wakePending: true,
    });
  });

  it("counts QUEUED/RUNNING jobs and RUNNING autosearch sweeps separately", () => {
    const jobs = [
      { id: "j1", kind: "workflow" as const, state: "QUEUED" },
      { id: "j2", kind: "workflow" as const, state: "RUNNING" },
      { id: "j3", kind: "autosearch" as const, state: "RUNNING" },
      { id: "j4", kind: "autosearch" as const, state: "PAUSED" },
      { id: "j5", kind: "conversion" as const, state: "COMPLETED" },
    ];
    expect(countRunningJobs(jobs)).toBe(3);
    expect(countRunningAutosearch(jobs)).toBe(1);
  });

  it("distinguishes background polling vs active SSE silence watch conditions", () => {
    expect(needsBackgroundPolling(null, {})).toBe(false);
    expect(needsBackgroundPolling(null, { a: { state: "running" } })).toBe(false);
    expect(needsBackgroundPolling(null, { a: { state: "waiting_approval" } })).toBe(false);
    expect(needsBackgroundPolling(null, { a: { state: "waiting_background" } })).toBe(true);
    expect(needsBackgroundPolling(null, { a: { state: "ended", wake_pending: true } })).toBe(true);
    expect(
      needsBackgroundPolling(
        { thread_id: "a", state: "ended", segment: null, active_run: null, jobs: [], wake: { pending: true } },
        {},
      ),
    ).toBe(true);

    expect(hasJobStatusTransition([{ id: "j1", kind: "workflow", state: "RUNNING" }], undefined)).toBe(false);
    expect(
      hasJobStatusTransition(
        [{ id: "j1", kind: "workflow", state: "COMPLETED" }],
        [{ id: "j1", kind: "workflow", state: "RUNNING" }],
      ),
    ).toBe(true);
  });

  it("computes idempotent joinStream and unseen wake refreshHistory actions", () => {
    const joined = new Set<string>();
    const action1 = computeFocusAction({
      focus: {
        thread_id: "t1",
        state: "running",
        segment: { run_id: "r-wake", kind: "wake", exit: "normal", exit_code: null, started_at: T0, ended_at: null },
        active_run: { run_id: "r-wake", kind: "wake", started_at: T0 },
        jobs: [],
        wake: { pending: false },
      },
      isLoading: false,
      joinedRunIds: joined,
      streamedRunIds: new Set(),
      prevMarker: null,
    });
    expect(action1.joinRunId).toBe("r-wake");
    expect(action1.refreshHistory).toBe(false);
    expect(joined.has("r-wake")).toBe(true);

    const action2 = computeFocusAction({
      focus: {
        thread_id: "t1",
        state: "ended",
        segment: { run_id: "r-fast", kind: "wake", exit: "normal", exit_code: null, started_at: T0, ended_at: T2 },
        active_run: null,
        jobs: [],
        wake: { pending: false },
      },
      isLoading: false,
      joinedRunIds: joined,
      streamedRunIds: new Set(),
      prevMarker: action1.nextMarker,
    });
    expect(action2.joinRunId).toBeNull();
    expect(action2.refreshHistory).toBe(true);

    // Starting from null segment baseline still triggers refreshHistory when an unseen wake ends later.
    const emptyBase = computeFocusAction({
      focus: { thread_id: "t1", state: "ended", segment: null, active_run: null, jobs: [], wake: { pending: false }, done_at: T0 },
      isLoading: false,
      joinedRunIds: new Set(),
      streamedRunIds: new Set(),
      prevMarker: null,
    });
    expect(emptyBase.refreshHistory).toBe(false);
    const doneAdvanced = computeFocusAction({
      focus: { thread_id: "t1", state: "ended", segment: null, active_run: null, jobs: [], wake: { pending: false }, done_at: T2 },
      isLoading: false,
      joinedRunIds: new Set(),
      streamedRunIds: new Set(),
      prevMarker: emptyBase.nextMarker,
    });
    expect(doneAdvanced.refreshHistory).toBe(true);
  });
});

describe("窗口标题与通知标题", () => {
  it("未读数前缀不叠加，清零时去掉", () => {
    expect(titleWithUnread("MSRyzen", 2)).toBe("(2) MSRyzen");
    expect(titleWithUnread("(2) MSRyzen", 3)).toBe("(3) MSRyzen");
    expect(titleWithUnread("(3) MSRyzen", 0)).toBe("MSRyzen");
  });

  it("长标题截断", () => {
    expect(shortTitle("a".repeat(50), 10)).toBe(`${"a".repeat(9)}…`);
  });
});

describe("activity 词典", () => {
  it("中英键集合相同且无空值", () => {
    const { zh, en } = activityDictionaries;
    expect(Object.keys(en).sort()).toEqual(Object.keys(zh).sort());
    for (const v of [...Object.values(zh), ...Object.values(en)]) expect(v.trim()).not.toBe("");
  });
});

describe("badgeCounts（桌面外壳角标）", () => {
  it("三类互斥：待批准；不在运行的未读按出错/其它分开；运行中与已读的不计", () => {
    const snap = {
      ap: { status: "interrupted" as const, done_at: T2 },
      run: { status: "busy" as const, done_at: T2 },
      err: { status: "error" as const, done_at: T2 },
      errRead: { status: "error" as const, done_at: T1 },
      un: { done_at: T2 },
      read: { done_at: T1 },
      fresh: { done_at: T2 },
    };
    const read = { ap: T0, run: T0, err: T1, errRead: T1, un: T1, read: T1 };
    expect(badgeCounts(snap, read)).toEqual({ attention: 1, error: 1, unread: 1 });
    expect(badgeCounts({}, {})).toEqual({ attention: 0, error: 0, unread: 0 });
  });

  it("每类封顶 999", () => {
    const snap = Object.fromEntries(Array.from({ length: 1200 }, (_, i) => [`t${i}`, { status: "interrupted" as const }]));
    expect(badgeCounts(snap, {}).attention).toBe(999);
  });
});

describe("loadNotify 默认值", () => {
  it("没存过时用给定的默认值（外壳默认开），存过的照旧", () => {
    window.localStorage.clear();
    expect(loadNotify()).toEqual(DEFAULT_NOTIFY);
    expect(loadNotify(SHELL_DEFAULT_NOTIFY)).toEqual({ system: true, showTitle: true });
    window.localStorage.setItem("msryzen.notify.v1", JSON.stringify({ system: false }));
    expect(loadNotify(SHELL_DEFAULT_NOTIFY)).toEqual({ system: false, showTitle: true });
    window.localStorage.clear();
  });
});

describe("pageTitle (browser tab)", () => {
  it("shows the conversation name, with the unread count in front", () => {
    expect(pageTitle("谱库迁移评估", "MSRyzen", 0)).toBe("谱库迁移评估");
    expect(pageTitle("谱库迁移评估", "MSRyzen", 2)).toBe("(2) 谱库迁移评估");
  });
  it("no name: the page's own title, without a stale prefix", () => {
    expect(pageTitle("", "(3) MSRyzen", 0)).toBe("MSRyzen");
    expect(pageTitle("  ", "MSRyzen", 1)).toBe("(1) MSRyzen");
  });
});

describe("computeClockOffsetMs", () => {
  it("computes signed offset from server now vs local timestamp and falls back to 0 on invalid input", () => {
    const local = Date.parse("2026-11-25T10:00:00.000Z");
    expect(computeClockOffsetMs("2026-11-25T10:00:12.500Z", local)).toBe(12_500);
    expect(computeClockOffsetMs("2026-11-25T09:59:55.000Z", local)).toBe(-5_000);
    expect(computeClockOffsetMs("not-an-iso", local)).toBe(0);
    expect(computeClockOffsetMs(null, local)).toBe(0);
  });
});
