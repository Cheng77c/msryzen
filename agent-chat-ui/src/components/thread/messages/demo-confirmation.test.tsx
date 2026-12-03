import { cleanup, render, screen } from "@testing-library/react";
import type { AIMessage, ToolMessage } from "@langchain/langgraph-sdk";
import { afterEach, expect, it } from "vitest";

import { ToolCalls } from "./tool-calls";

afterEach(cleanup);

it("shows the automatic sample confirmation without expanding the tool result", () => {
  const call = { name: "edit_workflow", args: {}, id: "sample-call", type: "tool_call" };
  const result = {
    type: "tool", name: "edit_workflow", tool_call_id: "sample-call",
    content: JSON.stringify({ ok: true, kind: "data", data: { applied: [
      { op: "propose_samples", status: "confirmed", auto_confirmed_demo: true },
    ] } }),
  } as ToolMessage;
  render(<ToolCalls toolCalls={[call] as AIMessage["tool_calls"]} results={{ "sample-call": result }} />);
  expect(screen.getByText("演示模式已自动确认样本清单")).toBeVisible();
});
