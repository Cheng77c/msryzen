import { test, expect } from "@playwright/test";
import {
  shouldPollTrees,
  POLL_INTERVAL_ACTIVE,
} from "../src/hooks/useTreePoller";
import type { FocusJob } from "../src/lib/thread-activity";

const makeJob = (id: string, state: string): FocusJob => ({
  id,
  kind: "workflow",
  label: id,
  state,
  error_code: null,
  submitted_at: "2026-11-23T00:00:00Z",
  started_at: null,
  backgrounded_at: null,
  ended_at: null,
  request_id: "req-1",
  will_wake: true,
});

test("shouldPollTrees returns true only when at least one focus job is RUNNING", () => {
  expect(shouldPollTrees([makeJob("j1", "COMPLETED"), makeJob("j2", "RUNNING")])).toBe(true);
  expect(shouldPollTrees([makeJob("j1", "QUEUED")])).toBe(false);
  expect(shouldPollTrees([makeJob("j1", "COMPLETED"), makeJob("j2", "FAILED")])).toBe(false);
  expect(shouldPollTrees([])).toBe(false);
  expect(POLL_INTERVAL_ACTIVE).toBe(2000);
});
