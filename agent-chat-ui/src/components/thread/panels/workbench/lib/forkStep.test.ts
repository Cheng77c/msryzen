import { describe, expect, it } from "vitest";

import type { Edge, Step } from "../../bottom-up/lib/nodeFromTool";
import { forkStep } from "./forkStep";

const STEPS: Step[] = [
  { step_id: "msconvert", tool: "msconvert", params: {} },
  { step_id: "topfd", tool: "topfd", params: { max_charge: 30 } },
  { step_id: "toppic", tool: "toppic", params: {} },
];
const EDGES: Edge[] = [
  { from: "msconvert", to: "topfd" },
  { from: "topfd", to: "toppic" },
];

function fork(stepId = "topfd") {
  const result = forkStep(STEPS, EDGES, stepId);
  if (!result) throw new Error("expected a fork");
  return result;
}

describe("forkStep", () => {
  it("copies the tool and params under a new step id", () => {
    const { steps, newStepId } = fork();

    expect(newStepId).not.toBe("topfd");
    expect(steps).toHaveLength(4);
    const forked = steps.find((s) => s.step_id === newStepId);
    expect(forked).toMatchObject({ tool: "topfd", params: { max_charge: 30 } });
  });

  it("hangs the copy off the same upstream, and wires nothing downstream", () => {
    const { edges, newStepId } = fork();

    // Same inputs as the original …
    expect(edges).toContainEqual({ from: "msconvert", to: newStepId });
    // … but its own output goes nowhere: it is an alternative to compare,
    // not a second path into toppic.
    expect(edges.filter((e) => e.from === newStepId)).toEqual([]);
    expect(edges).toHaveLength(3);
  });

  it("leaves the original graph untouched", () => {
    const before = JSON.parse(JSON.stringify({ STEPS, EDGES }));
    fork();
    expect({ STEPS, EDGES }).toEqual(before);
  });

  it("gives the copy its own params object", () => {
    const { steps, newStepId } = fork();

    const forked = steps.find((s) => s.step_id === newStepId)!;
    (forked.params as Record<string, unknown>).max_charge = 99;
    expect(STEPS[1].params).toEqual({ max_charge: 30 });
  });

  it("forks a root step even though it has no upstream", () => {
    const { edges, newStepId } = fork("msconvert");

    expect(edges.filter((e) => e.to === newStepId)).toEqual([]);
    expect(edges).toHaveLength(2);
  });

  it("keeps every fork distinct when a step is forked twice", () => {
    const first = fork();
    const second = forkStep(first.steps, first.edges, "topfd")!;

    expect(second.newStepId).not.toBe(first.newStepId);
    expect(new Set(second.steps.map((s) => s.step_id)).size).toBe(5);
  });

  it("does not inherit the original's pinned run", () => {
    // The pin names a node THIS step produced; a copy that has never run must
    // not claim it.
    const pinned: Step[] = [{ ...STEPS[1] }];
    (pinned[0] as Step & { pinned_run?: unknown }).pinned_run = {
      node_id: "node-1", output_files: ["/out/1"],
    };
    const result = forkStep(pinned, [], "topfd")!;

    const forked = result.steps.find((s) => s.step_id === result.newStepId)!;
    expect(forked).not.toHaveProperty("pinned_run");
  });

  it("is null for a step that is not there", () => {
    expect(forkStep(STEPS, EDGES, "ghost")).toBeNull();
  });
});
