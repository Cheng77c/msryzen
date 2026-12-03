import { expect, test } from "@playwright/test";
import {
  getJobTitle,
  getLogsTabLabel,
} from "../src/components/thread/jobs-panel/utils";

test("getJobTitle returns tool label for known tools", () => {
  expect(getJobTitle({ node_id: "n1", tool: "toppic" })).toBe("TopPIC");
  expect(getJobTitle({ node_id: "n2", tool: "msconvert" })).toBe("MSConvert");
  expect(getJobTitle({ node_id: "n3", tool: "topfd" })).toBe("TopFD");
});

test("getJobTitle falls back to 'Job' for unknown tool", () => {
  expect(getJobTitle({ node_id: "n4", tool: null })).toBe("Job");
  expect(getJobTitle({ node_id: "n5" })).toBe("Job");
});

test("getLogsTabLabel makes the count meaning explicit", () => {
  expect(getLogsTabLabel(1)).toBe("Logs · 1 line");
  expect(getLogsTabLabel(501)).toBe("Logs · 501 lines");
});
