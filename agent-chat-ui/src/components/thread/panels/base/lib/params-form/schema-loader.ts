// Schema loader — exposes the JSON Schemas already imported by validators.ts.
//
// validators.ts keeps the canonical static-import map; we mirror the bundled
// schemas here so form rendering code can read `properties`, `enum`, `default`,
// `primary`, etc. without duplicating the with-import boilerplate. A single
// pass reshapes each schema into a deterministic field list so the form can
// render primary fields first and advanced fields inside a collapsible.

import msconvertSchema from "../../../../../../generated/tool-params/msconvert.json" with { type: "json" };
import topfdSchema from "../../../../../../generated/tool-params/topfd.json" with { type: "json" };
import toppicSchema from "../../../../../../generated/tool-params/toppic.json" with { type: "json" };
import flashdeconvSchema from "../../../../../../generated/tool-params/flashdeconv.json" with { type: "json" };
import pbfgenSchema from "../../../../../../generated/tool-params/pbfgen.json" with { type: "json" };
import promexSchema from "../../../../../../generated/tool-params/promex.json" with { type: "json" };
import mspathfindertSchema from "../../../../../../generated/tool-params/mspathfindert.json" with { type: "json" };
import msfraggerClosedSchema from "../../../../../../generated/tool-params/msfragger-closed.json" with { type: "json" };
import percolatorSchema from "../../../../../../generated/tool-params/percolator.json" with { type: "json" };
import philosopherDatabaseSchema from "../../../../../../generated/tool-params/philosopher-database.json" with { type: "json" };
import philosopherReportSchema from "../../../../../../generated/tool-params/philosopher-report.json" with { type: "json" };
import ionquantSchema from "../../../../../../generated/tool-params/ionquant.json" with { type: "json" };

// The registry (GET /api/tools/{name}, prefetched) wins; the static imports
// above are the fallback and the only source for a tool it has not served.
import { schemaCache, type ToolDetail } from "../../../../../../lib/tool-registry/registry";

export type JsonSchemaFieldType =
  | "integer"
  | "number"
  | "boolean"
  | "string"
  | "string_enum"
  | "integer_enum"
  | "array_of_strings"
  | "unknown";

export interface SchemaFieldDescriptor {
  name: string;
  description: string;
  kind: JsonSchemaFieldType;
  default?: unknown;
  enum?: readonly (string | number)[];
  primary: boolean;
}

export interface ToolSchema {
  tool: string;
  title: string;
  fields: SchemaFieldDescriptor[];
  raw: unknown;
}

const RAW: Record<string, unknown> = {
  msconvert: msconvertSchema,
  topfd: topfdSchema,
  toppic: toppicSchema,
  flashdeconv: flashdeconvSchema,
  pbfgen: pbfgenSchema,
  promex: promexSchema,
  mspathfindert: mspathfindertSchema,
  "msfragger-closed": msfraggerClosedSchema,
  percolator: percolatorSchema,
  "philosopher-database": philosopherDatabaseSchema,
  "philosopher-report": philosopherReportSchema,
  ionquant: ionquantSchema,
};

type RawSchema = {
  title?: string;
  properties?: Record<string, unknown>;
};

function propertyKind(prop: Record<string, unknown>): JsonSchemaFieldType {
  const t = prop.type;
  const hasEnum = Array.isArray(prop.enum) && (prop.enum as unknown[]).length > 0;
  if (t === "integer") return hasEnum ? "integer_enum" : "integer";
  if (t === "number") return "number";
  if (t === "boolean") return "boolean";
  if (t === "string") return hasEnum ? "string_enum" : "string";
  if (t === "array") {
    const items = (prop.items ?? {}) as { type?: string };
    if (items.type === "string") return "array_of_strings";
  }
  return "unknown";
}

function buildFields(raw: RawSchema): SchemaFieldDescriptor[] {
  const props = raw.properties ?? {};
  const fields: SchemaFieldDescriptor[] = [];
  for (const [name, rawProp] of Object.entries(props)) {
    if (typeof rawProp !== "object" || rawProp === null) continue;
    const prop = rawProp as Record<string, unknown>;
    const kind = propertyKind(prop);
    fields.push({
      name,
      description: typeof prop.description === "string" ? prop.description : "",
      kind,
      default: prop.default,
      enum: Array.isArray(prop.enum) ? (prop.enum as readonly (string | number)[]) : undefined,
      primary: prop.primary === true,
    });
  }
  // Stable order: primary fields first (keep insertion order within each bucket).
  const primary = fields.filter((f) => f.primary);
  const advanced = fields.filter((f) => !f.primary);
  return [...primary, ...advanced];
}

const CACHE = new Map<string, ToolSchema>();
const FROM_REGISTRY = new WeakMap<ToolDetail, ToolSchema>();

/** A registry detail as a ToolSchema: `core_params` are the primary fields,
 *  in their declared order, ahead of everything else. */
function fromRegistry(tool: string, detail: ToolDetail): ToolSchema {
  const hit = FROM_REGISTRY.get(detail);
  if (hit) return hit;
  const base = buildToolSchemaFromRaw(tool, detail.params_schema);
  const core = detail.core_params;
  const rank = (name: string) => {
    const i = core.indexOf(name);
    return i < 0 ? core.length : i;
  };
  const fields = base.fields
    .map((f) => ({ ...f, primary: core.includes(f.name) }))
    .sort((a, b) => rank(a.name) - rank(b.name));
  const schema = { ...base, fields };
  FROM_REGISTRY.set(detail, schema);
  return schema;
}

export function getToolSchema(tool: string): ToolSchema {
  const detail = schemaCache.get(tool);
  if (detail) return fromRegistry(tool, detail);
  const cached = CACHE.get(tool);
  if (cached) return cached;
  const raw = (RAW[tool] ?? {}) as RawSchema;
  const fields = buildFields(raw);
  const schema: ToolSchema = {
    tool,
    title: raw.title ?? tool,
    fields,
    raw: RAW[tool],
  };
  CACHE.set(tool, schema);
  return schema;
}

export function getDefaultParams(tool: string): Record<string, unknown> {
  const schema = getToolSchema(tool);
  const out: Record<string, unknown> = {};
  for (const f of schema.fields) {
    if (f.default !== undefined) out[f.name] = f.default;
  }
  return out;
}

/**
 * Build a ToolSchema from an arbitrary raw JSON schema object. Use when the
 * caller already holds the schema (bottom-up panel loads fp-* schemas
 * dynamically). The returned ToolSchema is not cached.
 */
export function buildToolSchemaFromRaw(
  tool: string,
  raw: unknown,
): ToolSchema {
  const r = (raw ?? {}) as RawSchema;
  return {
    tool,
    title: r.title ?? tool,
    fields: buildFields(r),
    raw,
  };
}
