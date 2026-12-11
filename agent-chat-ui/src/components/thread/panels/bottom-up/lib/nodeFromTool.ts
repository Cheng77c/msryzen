// Build a new DAG step from a tool id, populating param defaults out of
// the synced JSON Schema. Step ids auto-increment with a numeric suffix
// so two msfragger steps in one DAG stay disambiguated.

export interface Step {
  step_id: string;
  tool: string;
  params?: Record<string, unknown>;
  /** Persisted canvas position (deferred #5). Optional — when absent the
   *  layout engine computes one from DAG topology. */
  position?: { x: number; y: number };
  /** Which artifact fills which input role. Edges give the order; they can't
   *  say what flows, so a raw-input tool needs `{spectra: {from: "workflow.raw"}}` to
   *  quantify the original runs instead of its predecessor's pseudo spectra.
   *  Carried through the canvas untouched — editing it is backend-only. */
  inputs?: Record<string, { from: string }>;
  /** Run this step once per artifact of the named upstream step (DIA-Umpire's
   *  _Q1/_Q2/_Q3). Display-only on the canvas. */
  map_over?: string;
}

export interface Edge {
  from: string;
  to: string;
}

/** Pull defaults out of a JSON Schema's `properties.{name}.default`. */
export function defaultsFromSchema(schema: unknown): Record<string, unknown> {
  if (!schema || typeof schema !== "object") return {};
  const props = (schema as { properties?: Record<string, unknown> }).properties;
  if (!props) return {};
  const out: Record<string, unknown> = {};
  for (const [name, def] of Object.entries(props)) {
    if (def && typeof def === "object" && "default" in (def as Record<string, unknown>)) {
      out[name] = (def as { default: unknown }).default;
    }
  }
  return out;
}

/** Compute a free step_id for a tool. Existing ids prevent collisions. */
export function nextStepId(tool: string, existingIds: Set<string>): string {
  // Most-used pattern in templates uses bare tool name when unique
  // (`step_id: search`, `step_id: rescore`). Fall back to numeric suffix.
  const base = tool.replace(/[^a-z0-9]+/gi, "_").toLowerCase();
  if (!existingIds.has(base)) return base;
  for (let i = 2; i < 999; i++) {
    const cand = `${base}_${i}`;
    if (!existingIds.has(cand)) return cand;
  }
  return `${base}_${Date.now()}`;
}

/** Create a fresh Step from a tool id + its loaded JSON schema. */
export function makeStep(
  tool: string,
  schema: unknown,
  existingIds: Set<string>,
): Step {
  return {
    step_id: nextStepId(tool, existingIds),
    tool,
    params: defaultsFromSchema(schema),
  };
}
