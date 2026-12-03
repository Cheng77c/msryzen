import type { Message } from "@langchain/langgraph-sdk";

// Temporary prefix kept until backend producers (goal, reason_steps, continuation) stop using it.
export const DO_NOT_RENDER_ID_PREFIX = "do-not-render-";

function readRecordField(obj: unknown, key: string): Record<string, unknown> | undefined {
  if (!obj || typeof obj !== "object" || Array.isArray(obj)) return undefined;
  const val = (obj as Record<string, unknown>)[key];
  return val && typeof val === "object" && !Array.isArray(val)
    ? (val as Record<string, unknown>)
    : undefined;
}

/** Return true for human messages carrying a plain-object platform_context payload. */
export function hasPlatformContext(
  m: { type?: unknown; additional_kwargs?: unknown } | null | undefined,
): boolean {
  if (!m || m.type !== "human") return false;
  const kwargs = readRecordField(m, "additional_kwargs");
  return readRecordField(kwargs, "platform_context") !== undefined;
}

/** Return true for internal platform messages that must stay out of rendered bubbles. */
export function isHiddenMessage(m: Message): boolean {
  if (m.id?.startsWith(DO_NOT_RENDER_ID_PREFIX)) return true;
  const kwargs = readRecordField(m, "additional_kwargs");
  if (kwargs?.skill_invocation) return true;
  if (hasPlatformContext(m)) return true;
  if (m.type !== "ai") return false;
  const meta = readRecordField(m, "response_metadata");
  return typeof meta?.task_continuation === "number";
}
