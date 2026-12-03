// The point of these: which tools can be validated is decided at run time by
// the registry, so a tool added to the backend needs no edit here.
import { afterEach, describe, expect, it } from "vitest";

import { resetToolRegistry, schemaCache, type ToolDetail } from "@/lib/tool-registry/registry";

import { __resetValidatorCachesForTests, validateParams } from "./validators";

/** A registry answer carrying just the parts validation reads. */
function servedByRegistry(name: string, paramsSchema: unknown): void {
  schemaCache.set(name, {
    name,
    params_schema: paramsSchema,
    core_params: [],
  } as unknown as ToolDetail);
}

const COUNT_SCHEMA = {
  $schema: "https://json-schema.org/draft/2020-12/schema",
  type: "object",
  properties: { count: { type: "integer", minimum: 1 } },
  required: ["count"],
};

afterEach(() => {
  resetToolRegistry();
  __resetValidatorCachesForTests();
});

describe("validateParams", () => {
  it("checks a tool the registry serves but this bundle has never heard of", () => {
    servedByRegistry("brand-new-tool", COUNT_SCHEMA);

    expect(validateParams("brand-new-tool", { count: 3 })).toEqual({
      valid: true,
      errors: [],
    });
    const bad = validateParams("brand-new-tool", { count: 0 });
    expect(bad.valid).toBe(false);
    expect(bad.errors.map((e) => e.field)).toEqual(["count"]);
  });

  it("leaves a tool neither source knows unchecked rather than failing it", () => {
    expect(validateParams("never-heard-of-it", { whatever: 1 })).toEqual({
      valid: true,
      errors: [],
    });
  });

  it("prefers the registry's schema over the bundled copy of the same tool", () => {
    // toppic is bundled, takes `threads` and refuses anything else;
    // the registry's answer wins even though the bundled one compiled first.
    expect(validateParams("toppic", { threads: 4 }).valid).toBe(true);
    servedByRegistry("toppic", COUNT_SCHEMA);
    expect(validateParams("toppic", { threads: 4 }).valid).toBe(false);
    expect(validateParams("toppic", { count: 2 }).valid).toBe(true);
  });
});
