import { describe, expect, it } from "vitest";

import { statusView } from "./NodeSummary";

describe("statusView (E1)", () => {
  it("a step waiting for room on the host has its own word and still counts as live", () => {
    expect(statusView("PENDING_RESOURCE")).toEqual({
      key: "nd.status.waitingResource", raw: "PENDING_RESOURCE", tone: "live",
    });
    expect(statusView("PENDING").key).toBe("nd.status.queued");
  });

  it("maps INTERRUPTED to nd.status.interrupted with muted tone", () => {
    expect(statusView("INTERRUPTED")).toEqual({
      key: "nd.status.interrupted", raw: "INTERRUPTED", tone: "muted",
    });
  });
});
