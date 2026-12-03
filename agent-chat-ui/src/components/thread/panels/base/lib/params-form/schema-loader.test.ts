import { afterEach, describe, expect, it } from "vitest";

import {
  resetToolRegistry,
  schemaCache,
  type ToolDetail,
} from "@/lib/tool-registry/registry";
import { getDefaultParams, getToolSchema } from "./schema-loader";

const BUNDLED = [
  "msconvert", "topfd", "toppic", "flashdeconv", "pbfgen", "promex",
  "mspathfindert", "msfragger-closed", "percolator", "philosopher-database",
  "philosopher-report", "ionquant",
] as const;

const WS_DEMO: ToolDetail = {
  name: "ws-demo",
  label: "WS Demo",
  summary: "",
  family: ["bottom-up", "database"],
  version: "1.0",
  origin: "workspace",
  available: true,
  unavailable_reason: null,
  multi_parent: "single",
  inputs: [],
  outputs: [],
  params_schema: {
    type: "object",
    properties: {
      mode: { type: "string", enum: ["a", "b"], default: "a", description: "mode" },
      threads: { type: "integer", default: 1, primary: true, description: "threads" },
    },
    additionalProperties: false,
  },
  core_params: ["threads"],
};

describe("schema-loader", () => {
  afterEach(() => resetToolRegistry());

  it("with an empty registry cache the 12 bundled tools read exactly as before", () => {
    const out = Object.fromEntries(
      BUNDLED.map((t) => {
        const s = getToolSchema(t);
        return [t, { title: s.title, fields: s.fields, defaults: getDefaultParams(t) }];
      }),
    );
    expect(out).toMatchSnapshot();
  });

  it("a workspace pack's schema comes from the registry cache, core params first", () => {
    schemaCache.set("ws-demo", WS_DEMO);
    const s = getToolSchema("ws-demo");
    expect(s.fields.map((f) => [f.name, f.primary])).toEqual([
      ["threads", true],
      ["mode", false],
    ]);
    expect(s.fields[1]).toMatchObject({ kind: "string_enum", enum: ["a", "b"] });
    expect(getDefaultParams("ws-demo")).toEqual({ threads: 1, mode: "a" });
  });

  it("a cached registry schema wins over the bundled one; clearing it falls back", () => {
    schemaCache.set("topfd", {
      ...WS_DEMO,
      name: "topfd",
      params_schema: { properties: { only_this: { type: "boolean", default: true } } },
      core_params: [],
    });
    expect(getToolSchema("topfd").fields.map((f) => f.name)).toEqual(["only_this"]);
    resetToolRegistry();
    expect(getToolSchema("topfd").fields.length).toBeGreaterThan(1);
  });
});
