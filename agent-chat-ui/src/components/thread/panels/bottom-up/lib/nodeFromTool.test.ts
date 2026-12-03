import { describe, expect, it } from "vitest";

import { defaultsFromSchema, makeStep, nextStepId } from "./nodeFromTool";

describe("defaultsFromSchema", () => {
  it("returns {} for falsy / non-object schema", () => {
    expect(defaultsFromSchema(null)).toEqual({});
    expect(defaultsFromSchema(undefined)).toEqual({});
    expect(defaultsFromSchema("string")).toEqual({});
    expect(defaultsFromSchema(42)).toEqual({});
  });

  it("returns {} when no properties", () => {
    expect(defaultsFromSchema({})).toEqual({});
    expect(defaultsFromSchema({ type: "object" })).toEqual({});
  });

  it("collects defaults from properties", () => {
    expect(
      defaultsFromSchema({
        properties: {
          threads: { type: "integer", default: 4 },
          gzip: { type: "boolean", default: false },
          tag: { type: "string", default: "x" },
        },
      }),
    ).toEqual({ threads: 4, gzip: false, tag: "x" });
  });

  it("skips properties without a default key", () => {
    expect(
      defaultsFromSchema({
        properties: {
          required_field: { type: "string" },
          with_default: { type: "string", default: "yes" },
        },
      }),
    ).toEqual({ with_default: "yes" });
  });

  it("preserves null defaults", () => {
    expect(
      defaultsFromSchema({ properties: { x: { default: null } } }),
    ).toEqual({ x: null });
  });
});

describe("nextStepId", () => {
  it("returns bare tool name when free", () => {
    expect(nextStepId("topfd", new Set())).toBe("topfd");
  });

  it("normalises non-alphanumerics to underscore", () => {
    expect(nextStepId("MSFragger-DIA!", new Set())).toBe("msfragger_dia_");
  });

  it("appends numeric suffix on collision", () => {
    expect(nextStepId("topfd", new Set(["topfd"]))).toBe("topfd_2");
  });

  it("scans forward to next free suffix", () => {
    expect(nextStepId("x", new Set(["x", "x_2", "x_3"]))).toBe("x_4");
  });
});

describe("makeStep", () => {
  it("returns a step with id, tool, and defaults", () => {
    const step = makeStep(
      "topfd",
      { properties: { threads: { default: 4 } } },
      new Set(),
    );
    expect(step.step_id).toBe("topfd");
    expect(step.tool).toBe("topfd");
    expect(step.params).toEqual({ threads: 4 });
  });

  it("disambiguates step_id given existing ids", () => {
    const step = makeStep("topfd", {}, new Set(["topfd", "topfd_2"]));
    expect(step.step_id).toBe("topfd_3");
  });

  it("yields empty params when schema has no defaults", () => {
    const step = makeStep("toppic", null, new Set());
    expect(step.params).toEqual({});
  });
});
