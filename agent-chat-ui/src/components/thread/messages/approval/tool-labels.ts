import type { TranslationKey, Translator } from "@/i18n";
import { TOOL_DISPLAY } from "@/i18n/tool-names";
import { lookupToolLabel } from "../../../../lib/tool-registry/registry";

// Platform agent tools whose display name is localized prose rather than a tool pack label.
const TOOL_LABEL_KEYS: Record<string, TranslationKey> = {
  start_autosearch: "tool.startSweepRun",
  python_kernel: "tool.pythonKernel",
  terminal: "tool.terminal",
  "terminal.write": "tool.terminalWrite",
  bash: "tool.bash",
};

export function formatToolLabel(
  tool: string | null | undefined,
  t: Translator,
): string {
  if (!tool) return "tool";
  const registryLabel = lookupToolLabel(tool);
  if (registryLabel) return registryLabel;
  const key = TOOL_LABEL_KEYS[tool.toLowerCase()];
  return key ? t(key) : tool;
}

/** Friendly label for fallback permission cards and notes, including agent tools. */
export function resolvePermissionToolDisplay(
  tool: string | null | undefined,
  t: Translator,
): { label: string; isVerbPhrase: boolean } {
  if (!tool) return { label: "tool", isVerbPhrase: false };
  const label = formatToolLabel(tool, t);
  if (label !== tool) return { label, isVerbPhrase: false };
  const spec = TOOL_DISPLAY[tool];
  if (spec) return { label: t(spec.key), isVerbPhrase: true };
  return { label: tool, isVerbPhrase: false };
}
