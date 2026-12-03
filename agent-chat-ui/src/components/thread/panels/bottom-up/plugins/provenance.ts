import type { Translator } from "@/i18n";
import type { ResolvedInput } from "../hooks/useDagTabStatus";

export type SourceBadge = {
  kind: "upstream" | "param" | "external";
  label: string;
};

/** Map a resolved input's wiring to the source badge shown on the node's
 *  inputs panel. Mirrors dag_runner's three wiring kinds. */
export function describeResolvedInput(
  ri: ResolvedInput,
  t: Translator,
): SourceBadge {
  if (ri.wiring === "exposure") {
    return { kind: "external", label: t("provenance.external") };
  }
  const tool = ri.source_tool ?? ri.source_step_id ?? t("provenance.upstream");
  if (ri.wiring === "param_injection") {
    return { kind: "param", label: t("provenance.paramInjection", { tool }) };
  }
  return { kind: "upstream", label: tool };
}
