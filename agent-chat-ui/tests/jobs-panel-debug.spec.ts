import { expect, test } from "@playwright/test";
import {
  getJobDebugPayload,
  hasJobDebugPayload,
} from "../src/components/thread/jobs-panel/debug-utils";

test("hasJobDebugPayload returns true when metadata or log_file is present", () => {
  expect(
    hasJobDebugPayload({
      node_id: "n1",
      metadata: { analysis: { verdict: "usable" } },
    }),
  ).toBe(true);
  expect(
    hasJobDebugPayload({
      node_id: "n2",
      log_file: "/workspace/jobs/n2/topfd_stdout.log",
    }),
  ).toBe(true);
});

test("getJobDebugPayload preserves nested analysis metadata", () => {
  expect(
    getJobDebugPayload({
      node_id: "n1",
      output_dir: "/workspace/jobs/n1",
      log_file: "/workspace/jobs/n1/topfd_stdout.log",
      metadata: { analysis: { verdict: "usable", warnings: ["sparse"] } },
    }),
  ).toEqual({
    output_dir: "/workspace/jobs/n1",
    log_file: "/workspace/jobs/n1/topfd_stdout.log",
    metadata: { analysis: { verdict: "usable", warnings: ["sparse"] } },
  });
});
