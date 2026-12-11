import { afterEach, describe, expect, it } from "vitest";

import {
  resetToolRegistry,
  schemaCache,
  type ToolDetail,
} from "@/lib/tool-registry/registry";
import { getDefaultParams, getToolSchema } from "./schema-loader";

const USER_PACK_DEMO: ToolDetail = {
  name: "ws-demo",
  label: "WS Demo",
  summary: "",
  family: ["bottom-up", "database"],
  version: "1.0",
  origin: "user",
  available: true,
  unavailable_reason: null,
  multi_parent: "single",
  inputs: [],
  outputs: [],
  params_schema: {
    type: "object",
    properties: {
      mode: { type: "string", enum: ["a", "b"], default: "a", description: "mode" },
      threads: {
        type: "integer",
        default: 1,
        minimum: 1,
        maximum: 16,
        primary: true,
        description: "threads",
      },
      fdr: {
        type: "number",
        default: 0.01,
        exclusiveMinimum: 0,
        maximum: 1,
        description: "fdr cutoff",
      },
      extra_cmdline: {
        type: "string",
        default: "",
        description: "extra native flags",
      },
    },
    additionalProperties: false,
  },
  core_params: ["threads"],
  escape_hatches: [{ param: "extra_cmdline", style: "argv" }],
};

describe("schema-loader", () => {
  afterEach(() => resetToolRegistry());

  it("returns null when the tool is absent from the registry cache (no bundled fallback)", () => {
    expect(getToolSchema("topfd")).toBeNull();
    expect(getToolSchema("msconvert")).toBeNull();
    expect(getToolSchema("unknown-tool")).toBeNull();
    expect(getDefaultParams("topfd")).toEqual({});
  });

  it("reads a user pack schema from the registry cache with core params first, ranges, and hatches", () => {
    schemaCache.set("ws-demo", USER_PACK_DEMO);
    const s = getToolSchema("ws-demo");
    expect(s).not.toBeNull();
    expect(s!.fields.map((f) => [f.name, f.primary])).toEqual([
      ["threads", true],
      ["mode", false],
      ["fdr", false],
      ["extra_cmdline", false],
    ]);
    expect(s!.fields[0]).toMatchObject({ kind: "integer", minimum: 1, maximum: 16 });
    expect(s!.fields[1]).toMatchObject({ kind: "string_enum", enum: ["a", "b"] });
    expect(s!.fields[2]).toMatchObject({ kind: "number", exclusiveMinimum: 0, maximum: 1 });
    expect(s!.escapeHatches).toEqual([{ param: "extra_cmdline", style: "argv" }]);
    expect(getDefaultParams("ws-demo")).toEqual({
      threads: 1,
      mode: "a",
      fdr: 0.01,
      extra_cmdline: "",
    });
  });

  it("clearing the registry cache removes the schema rather than falling back to bundled copies", () => {
    schemaCache.set("topfd", {
      ...USER_PACK_DEMO,
      name: "topfd",
      params_schema: { properties: { only_this: { type: "boolean", default: true } } },
      core_params: [],
      escape_hatches: [],
    });
    expect(getToolSchema("topfd")?.fields.map((f) => f.name)).toEqual(["only_this"]);
    resetToolRegistry();
    expect(getToolSchema("topfd")).toBeNull();
  });
});
