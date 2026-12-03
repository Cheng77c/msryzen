/** Preserve a server refusal across the custom API and FastAPI error shapes. */
export function apiError(body: unknown, fallback: string): string {
  if (body && typeof body === "object") {
    const value = body as { error?: unknown; detail?: unknown; message?: unknown };
    for (const reason of [value.error, value.detail, value.message]) {
      if (typeof reason === "string" && reason) return reason;
    }
  }
  return fallback;
}
