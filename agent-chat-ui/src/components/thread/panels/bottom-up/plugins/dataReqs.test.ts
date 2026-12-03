import { describe, expect, it } from "vitest";

import type { Step } from "../lib/nodeFromTool";
import { getStepDataReqs, isReqSatisfiedByUpstream } from "./dataReqs";

const msfragger: Step = { step_id: "msfragger", tool: "msfragger-closed" };
const phDb: Step = { step_id: "philosopher-db", tool: "philosopher-database" };

describe("dataReqs — upstream-satisfied requirements", () => {
  it("isReqSatisfiedByUpstream requires the provider to be an ancestor", () => {
    const req = getStepDataReqs("msfragger-closed")[0];
    const edges = [{ from: phDb.step_id, to: msfragger.step_id }];
    expect(
      isReqSatisfiedByUpstream(
        req,
        [phDb, msfragger],
        edges,
        msfragger.step_id,
      ),
    ).toBe(true);
    expect(
      isReqSatisfiedByUpstream(
        req,
        [phDb, msfragger],
        [],
        msfragger.step_id,
      ),
    ).toBe(false);
  });

  it("a requirement without a provider tool is never satisfied upstream", () => {
    const req = getStepDataReqs("philosopher-database")[0];
    expect(req.storage).toBe("tab");
    expect(isReqSatisfiedByUpstream(req, [phDb], [], phDb.step_id)).toBe(false);
  });
});
