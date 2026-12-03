import type { TranslationKey, Translator } from "@/i18n";
import { TOOL_DISPLAY } from "@/i18n/tool-names";
import { registryCache } from "../../../../lib/tool-registry/registry";

// Display labels for runtime tools surfaced in the approval form. The
// registry's label wins; this table is the fallback.
const TOOL_DISPLAY_LABELS: Record<string, string> = {
  msconvert: "MSConvert",
  topfd: "TopFD",
  toppic: "TopPIC",
  flashdeconv: "FlashDeconv",
  pbfgen: "PbfGen",
  promex: "ProMex",
  mspathfindert: "MSPathFinderT",
};

// The few whose display name is prose rather than a product name.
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
  const key = TOOL_LABEL_KEYS[tool.toLowerCase()];
  return (
    registryCache.byName[tool]?.label ??
    (key ? t(key) : TOOL_DISPLAY_LABELS[tool.toLowerCase()]) ??
    tool
  );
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
