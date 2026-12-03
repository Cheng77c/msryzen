import { expect, it } from "vitest";
import * as activity from "./activity-segment";

it("a separately rendered lead message does not repeat its reasoning inside the activity", () => {
  const entries: any[] = [
    // Longer than the short-narration limit (280 chars), so the lead stays a message of its own.
    { message: { id: "lead", type: "ai", content: "Preparing the next step. " + "Checking the inputs first. ".repeat(12),
        additional_kwargs: { reasoning_content: "lead-reasoning" },
        tool_calls: [{ id: "c1", name: "bash", args: {} }] }, trailingArtifacts: [] },
    { message: { id: "t1", type: "tool", content: "ok", name: "bash", tool_call_id: "c1" }, trailingArtifacts: [] },
    { message: { id: "next", type: "ai", content: "", tool_calls: [{ id: "c2", name: "bash", args: {} }] }, trailingArtifacts: [] },
    { message: { id: "t2", type: "tool", content: "ok", name: "bash", tool_call_id: "c2" }, trailingArtifacts: [] },
    { message: { id: "final", type: "ai", content: "Done" }, trailingArtifacts: [] },
  ];
  const items = activity.segmentActivity(entries);
  const lead = items.find((i) => i.kind === "message" && i.entry.message.id === "lead");
  const segment = items.find((i) => i.kind === "activity");
  expect(lead).toBeDefined();
  expect(segment).toBeDefined();
  // AssistantMessage always renders the reasoning of a separately rendered lead.
  const aggregate = (activity as any).activityReasoning?.((segment as any).entries) ?? "";
  expect(aggregate).not.toContain("lead-reasoning");
});
