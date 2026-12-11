// Parameter validation reads exclusively from the live tool registry cache
// (no static bundled fallback).
import { afterEach, describe, expect, it } from "vitest";

import { resetToolRegistry, schemaCache, type ToolDetail } from "@/lib/tool-registry/registry";

import { __resetValidatorCachesForTests, validateParams } from "./validators";

function servedByRegistry(name: string, paramsSchema: unknown): void {
  schemaCache.set(name, {
    name,
    params_schema: paramsSchema,
    core_params: [],
  } as unknown as ToolDetail);
}

const BOUNDED_SCHEMA = {
  $schema: "https://json-schema.org/draft/2020-12/schema",
  type: "object",
  properties: {
    count: { type: "integer", minimum: 1, maximum: 10 },
    fdr: { type: "number", exclusiveMinimum: 0, maximum: 1 },
  },
  required: ["count"],
  additionalProperties: false,
};

afterEach(() => {
  resetToolRegistry();
  __resetValidatorCachesForTests();
});

describe("validateParams", () => {
  it("validates a user pack tool served by the registry", () => {
    servedByRegistry("user-pack-tool", BOUNDED_SCHEMA);

    expect(validateParams("user-pack-tool", { count: 3, fdr: 0.01 })).toEqual({
      valid: true,
      errors: [],
    });
  });

  it("enforces minimum, maximum, and exclusiveMinimum boundaries", () => {
    servedByRegistry("user-pack-tool", BOUNDED_SCHEMA);

    expect(validateParams("user-pack-tool", { count: 1, fdr: 1 }).valid).toBe(true);
    expect(validateParams("user-pack-tool", { count: 10, fdr: 0.0001 }).valid).toBe(true);

    const belowMin = validateParams("user-pack-tool", { count: 0 });
    expect(belowMin.valid).toBe(false);
    expect(belowMin.errors.map((e) => e.field)).toEqual(["count"]);

    const aboveMax = validateParams("user-pack-tool", { count: 11 });
    expect(aboveMax.valid).toBe(false);
    expect(aboveMax.errors.map((e) => e.field)).toEqual(["count"]);

    const atExclMin = validateParams("user-pack-tool", { count: 2, fdr: 0 });
    expect(atExclMin.valid).toBe(false);
    expect(atExclMin.errors.map((e) => e.field)).toEqual(["fdr"]);
  });

  it("rejects unknown parameters when additionalProperties is false", () => {
    servedByRegistry("user-pack-tool", BOUNDED_SCHEMA);

    const res = validateParams("user-pack-tool", { count: 2, bogus_param: "x" });
    expect(res.valid).toBe(false);
    expect(res.errors.map((e) => e.field)).toContain("bogus_param");
  });

  it("does not silently fall back to bundled copies when registry cache is empty", () => {
    // Previously `toppic` fell back to a bundled JSON file and rejected unknown keys.
    expect(validateParams("toppic", { not_a_toppic_param: 1 })).toEqual({
      valid: true,
      errors: [],
    });
    expect(validateParams("never-heard-of-it", { whatever: 1 })).toEqual({
      valid: true,
      errors: [],
    });
  });
});
