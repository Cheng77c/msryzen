// JSON Schema driven parameter validation.
//
// Two sources, in this order — the same order schema-loader.ts renders from,
// so the form and the check can never disagree:
//
//   1. the tool registry (`GET /api/tools/{name}`, prefetched into
//      `schemaCache`). This is what lets a tool added to the backend be
//      validated here with no frontend change at all;
//   2. the schemas bundled at build time into src/generated/tool-params/ by
//      scripts/sync-tool-schemas.mjs from the backend source of truth under
//      topdown_agent/schemas/tool-params/. They keep validation working while
//      the registry is unavailable. Never fetch them over HTTP; never edit
//      the generated copy.
//
// The bundled copies are imported statically so validation is sync and both
// Next.js bundling and Node (test) runtime resolve them uniformly via
// relative paths — no tsconfig-paths plugin needed. A tool neither source
// knows is not an error: its parameters simply go unchecked.

import Ajv2020 from "ajv/dist/2020.js";
import type { ValidateFunction, ErrorObject } from "ajv";
import addFormats from "ajv-formats";

import { schemaCache } from "@/lib/tool-registry/registry";

import msconvertSchema from "../../../../../generated/tool-params/msconvert.json" with { type: "json" };
import topfdSchema from "../../../../../generated/tool-params/topfd.json" with { type: "json" };
import toppicSchema from "../../../../../generated/tool-params/toppic.json" with { type: "json" };
import flashdeconvSchema from "../../../../../generated/tool-params/flashdeconv.json" with { type: "json" };
import pbfgenSchema from "../../../../../generated/tool-params/pbfgen.json" with { type: "json" };
import promexSchema from "../../../../../generated/tool-params/promex.json" with { type: "json" };
import mspathfindertSchema from "../../../../../generated/tool-params/mspathfindert.json" with { type: "json" };
import msfraggerClosedSchema from "../../../../../generated/tool-params/msfragger-closed.json" with { type: "json" };
import percolatorSchema from "../../../../../generated/tool-params/percolator.json" with { type: "json" };
import philosopherDatabaseSchema from "../../../../../generated/tool-params/philosopher-database.json" with { type: "json" };
import philosopherReportSchema from "../../../../../generated/tool-params/philosopher-report.json" with { type: "json" };
import ionquantSchema from "../../../../../generated/tool-params/ionquant.json" with { type: "json" };

export type FieldError = { field: string; message: string };

// Bundled fallback schemas. Assembled after imports so a missing schema at
// compile time becomes a loud build error. This map names files, not the set
// of tools the app supports — that set comes from the registry.
const SCHEMAS: Record<string, unknown> = {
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

/** The schema to check `tool` against, or undefined when neither source has
 *  one. Registry first: it is served by the same backend that will run the
 *  tool, and it covers tools that postdate this bundle. */
function schemaFor(tool: string): unknown {
  return schemaCache.get(tool)?.params_schema ?? SCHEMAS[tool];
}

// Single Ajv instance for the module; compiled validators cached by schema
// object rather than by tool name, because a tool's registry schema can
// arrive after its bundled fallback has already been compiled.
let ajvInstance: Ajv2020 | null = null;
const validatorCache = new Map<object, ValidateFunction>();

function getAjv(): Ajv2020 {
  if (ajvInstance) return ajvInstance;
  // Use the Draft 2020-12 Ajv build — schemas declare
  // $schema = "https://json-schema.org/draft/2020-12/schema".
  // strict:false so the `primary` metadata key (backend-only marker) doesn't
  // raise unknown-keyword errors.
  const ajv = new Ajv2020({ allErrors: true, strict: false });
  addFormats(ajv);
  ajvInstance = ajv;
  return ajv;
}

function getValidator(schema: object): ValidateFunction {
  const cached = validatorCache.get(schema);
  if (cached) return cached;
  const validator = getAjv().compile(schema);
  validatorCache.set(schema, validator);
  return validator;
}

function ajvErrorToFieldError(err: ErrorObject): FieldError {
  // instancePath looks like "/max_charge"; strip the leading slash.
  let field = err.instancePath.replace(/^\//, "");
  if (!field) {
    const missing = (err.params as { missingProperty?: string } | undefined)
      ?.missingProperty;
    if (missing) field = missing;
    else if (err.keyword === "additionalProperties") {
      const extra = (err.params as { additionalProperty?: string } | undefined)
        ?.additionalProperty;
      field = extra ?? "";
    }
  }
  return {
    field,
    message: err.message ?? "invalid value",
  };
}

export function validateParams(
  tool: string,
  params: Record<string, unknown>,
): { valid: boolean; errors: FieldError[] } {
  const schema = schemaFor(tool);
  // Neither the registry nor the bundle knows this tool. Nothing to check
  // against, so nothing is wrong — the form stays usable and the backend
  // remains the authority.
  if (typeof schema !== "object" || schema === null) {
    return { valid: true, errors: [] };
  }
  const validator = getValidator(schema);
  const valid = validator(params) as boolean;
  if (valid) return { valid: true, errors: [] };
  const errors = (validator.errors ?? []).map(ajvErrorToFieldError);
  return { valid: false, errors };
}

// Test-only helpers: force a missing-schema error path and clear caches.
export function __resetValidatorCachesForTests(): void {
  validatorCache.clear();
  ajvInstance = null;
}

export function __setSchemaForTests(tool: string, schema: unknown): void {
  SCHEMAS[tool] = schema;
}
