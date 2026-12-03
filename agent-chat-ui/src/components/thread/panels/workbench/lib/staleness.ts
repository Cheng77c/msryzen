// Value comparison for parameter edits (see editedKeys.ts).

/** Stable JSON — object keys sorted at every depth, so the order a form or an
 *  endpoint happens to emit keys in never reads as a difference. */
function canonical(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(canonical);
  if (value && typeof value === "object") {
    return Object.fromEntries(
      Object.entries(value as Record<string, unknown>)
        .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
        .map(([key, v]) => [key, canonical(v)]),
    );
  }
  return value;
}

/** Two parameter values are the same when their canonical forms are: key order and object
 *  identity do not matter. */
export function sameValue(a: unknown, b: unknown): boolean {
  return JSON.stringify(canonical(a) ?? null) === JSON.stringify(canonical(b) ?? null);
}
