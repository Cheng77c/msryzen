// Fork a step — a copy fed by the same upstream, to try other params against
// the same inputs (design §9.2, C2b Task 4).
//
// Pure graph-document surgery. The old `POST /nodes/{id}/fork` belongs to the
// DRAFT-node model and has no part here: on the workbench a fork is just
// another step on the canvas until someone runs it.

import { nextStepId, type Edge, type Step } from "../../bottom-up/lib/nodeFromTool";

export function forkStep(
  steps: readonly Step[],
  edges: readonly Edge[],
  stepId: string,
): { steps: Step[]; edges: Edge[]; newStepId: string } | null {
  const original = steps.find((s) => s.step_id === stepId);
  if (!original) return null;

  const newStepId = nextStepId(
    original.tool,
    new Set(steps.map((s) => s.step_id)),
  );
  // A pinned run belongs to the step that produced it. The copy has never run,
  // so it must not inherit the pin and claim another step's products.
  const { pinned_run: _pinned, ...rest } = original as Step & { pinned_run?: unknown };
  const copy: Step = {
    ...rest,
    step_id: newStepId,
    // Its own params object, so editing the fork never edits the original.
    params: { ...(original.params ?? {}) },
  };

  // The same inputs, so the two are comparable. Its output goes nowhere: a
  // fork is an alternative to weigh, not a second path into the downstream.
  const inherited = edges
    .filter((e) => e.to === stepId)
    .map((e) => ({ from: e.from, to: newStepId }));

  return {
    steps: [...steps, copy],
    edges: [...edges, ...inherited],
    newStepId,
  };
}
