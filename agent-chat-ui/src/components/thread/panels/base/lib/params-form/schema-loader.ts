// Schema loader — builds form field descriptors exclusively from the live tool
// registry cache (`GET /api/tools/{name}`).
//
// No static bundled schema copies exist; when a tool's schema is not in
// `schemaCache`, `getToolSchema` returns `null` so callers surface a loading
// or error state instead of silently falling back to stale copies.

import {
  schemaCache,
  type ToolDetail,
  type ToolEscapeHatch,
} from "../../../../../../lib/tool-registry/registry";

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
  minimum?: number;
  maximum?: number;
  exclusiveMinimum?: number;
  primary: boolean;
}

export interface ToolSchema {
  tool: string;
  title: string;
  fields: SchemaFieldDescriptor[];
  escapeHatches: ToolEscapeHatch[];
  raw: unknown;
}

type RawSchema = {
  title?: string;
  properties?: Record<string, unknown>;
};

const propertyKind = (prop: Record<string, unknown>): JsonSchemaFieldType => {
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
};

const numberOrUndefined = (v: unknown): number | undefined =>
  typeof v === "number" && Number.isFinite(v) ? v : undefined;

const buildFields = (raw: RawSchema): SchemaFieldDescriptor[] => {
  const props = raw.properties ?? {};
  const fields: SchemaFieldDescriptor[] = [];
  for (const [name, rawProp] of Object.entries(props)) {
    if (typeof rawProp !== "object" || rawProp === null) continue;
    const prop = rawProp as Record<string, unknown>;
    fields.push({
      name,
      description: typeof prop.description === "string" ? prop.description : "",
      kind: propertyKind(prop),
      default: prop.default,
      enum: Array.isArray(prop.enum) ? (prop.enum as readonly (string | number)[]) : undefined,
      minimum: numberOrUndefined(prop.minimum),
      maximum: numberOrUndefined(prop.maximum),
      exclusiveMinimum: numberOrUndefined(prop.exclusiveMinimum),
      primary: prop.primary === true,
    });
  }
  const primary = fields.filter((f) => f.primary);
  const advanced = fields.filter((f) => !f.primary);
  return [...primary, ...advanced];
};

const FROM_REGISTRY = new WeakMap<ToolDetail, ToolSchema>();

/** Project a registry `ToolDetail` into a `ToolSchema` with `core_params` first. */
const fromRegistry = (tool: string, detail: ToolDetail): ToolSchema => {
  const hit = FROM_REGISTRY.get(detail);
  if (hit) return hit;
  const hatches = Array.isArray(detail.escape_hatches) ? detail.escape_hatches : [];
  const base = buildToolSchemaFromRaw(tool, detail.params_schema, hatches);
  const core = Array.isArray(detail.core_params) ? detail.core_params : null;
  const fields = core
    ? (() => {
        const rank = (name: string) => {
          const i = core.indexOf(name);
          return i < 0 ? core.length : i;
        };
        return base.fields
          .map((f) => ({ ...f, primary: core.includes(f.name) }))
          .sort((a, b) => rank(a.name) - rank(b.name));
      })()
    : base.fields;
  const schema: ToolSchema = { ...base, fields, escapeHatches: hatches };
  FROM_REGISTRY.set(detail, schema);
  return schema;
};

export const getToolSchema = (tool: string): ToolSchema | null => {
  const detail = schemaCache.get(tool);
  if (!detail) return null;
  return fromRegistry(tool, detail);
};

export const getDefaultParams = (tool: string): Record<string, unknown> => {
  const schema = getToolSchema(tool);
  if (!schema) return {};
  const out: Record<string, unknown> = {};
  for (const f of schema.fields) {
    if (f.default !== undefined) out[f.name] = f.default;
  }
  return out;
};

/** Build an uncached `ToolSchema` directly from a raw JSON Schema object. */
export const buildToolSchemaFromRaw = (
  tool: string,
  raw: unknown,
  escapeHatches: ToolEscapeHatch[] = [],
): ToolSchema => {
  const r = (raw ?? {}) as RawSchema;
  return {
    tool,
    title: r.title ?? tool,
    fields: buildFields(r),
    escapeHatches,
    raw,
  };
};
