// JSON Schema driven parameter validation.
//
// Reads schemas exclusively from the live tool registry cache
// (`GET /api/tools/{name}`, stored in `schemaCache`), or an explicit
// `schemaOverride` passed by the form. No static bundled copies exist.

import Ajv2020 from "ajv/dist/2020.js";
import type { ValidateFunction, ErrorObject } from "ajv";
import addFormats from "ajv-formats";

import { schemaCache } from "@/lib/tool-registry/registry";

export type FieldError = { field: string; message: string };

const schemaFor = (tool: string): unknown => schemaCache.get(tool)?.params_schema;

// Single Ajv instance for the module; compiled validators are cached by
// schema object identity so refreshed registry schemas recompile cleanly.
let ajvInstance: Ajv2020 | null = null;
const validatorCache = new Map<object, ValidateFunction>();

const getAjv = (): Ajv2020 => {
  if (ajvInstance) return ajvInstance;
  // Draft 2020-12 Ajv build; strict:false allows the `primary` metadata key.
  const ajv = new Ajv2020({ allErrors: true, strict: false });
  addFormats(ajv);
  ajvInstance = ajv;
  return ajv;
};

const getValidator = (schema: object): ValidateFunction => {
  const cached = validatorCache.get(schema);
  if (cached) return cached;
  const validator = getAjv().compile(schema);
  validatorCache.set(schema, validator);
  return validator;
};

const ajvErrorToFieldError = (err: ErrorObject): FieldError => {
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
};

export const validateParams = (
  tool: string,
  params: Record<string, unknown>,
  schemaOverride?: unknown,
): { valid: boolean; errors: FieldError[] } => {
  const schema = schemaOverride ?? schemaFor(tool);
  if (typeof schema !== "object" || schema === null) {
    return { valid: true, errors: [] };
  }
  const validator = getValidator(schema);
  const valid = validator(params) as boolean;
  if (valid) return { valid: true, errors: [] };
  const errors = (validator.errors ?? []).map(ajvErrorToFieldError);
  return { valid: false, errors };
};

// Test-only helper to reset compiled validator caches between runs.
export const __resetValidatorCachesForTests = (): void => {
  validatorCache.clear();
  ajvInstance = null;
};
