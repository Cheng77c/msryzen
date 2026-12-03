// Type-checked wiring (design §7.5). An edge from → to is allowed when some
// type the upstream tool declares it produces satisfies one of the downstream
// tool's declared input slots — the same question the backend's binder asks.
//
// This replaces the hand-written tool-pair whitelist only where both ends
// actually declare their slots. A workspace pack that shipped no
// `inputs`/`outputs`, or a registry / type table that has not loaded yet,
// falls back to `isConnectionAllowed` so nothing gets stricter by accident.

import {
  satisfies,
  type ArtifactTypeTable,
} from "@/lib/tool-registry/artifact-types";
import type { Translator } from "@/i18n";
import type { RegistryTool } from "@/lib/tool-registry/registry";
import { isConnectionAllowed } from "../../bottom-up/plugins/connectionRules";

export type ConnectVerdict = {
  ok: boolean;
  /** Why not, in the user's language, naming both sides' types. Only set when
   *  `ok` is false AND the decision came from the declarations. */
  reason?: string;
  /** Which declared output satisfied which slot. Only set when `ok` is true
   *  and the decision came from the declarations. */
  via?: { output_type: string; slot: string };
};

export function canConnect(
  fromTool: string,
  toTool: string,
  byName: Record<string, RegistryTool>,
  types: ArtifactTypeTable,
  t: Translator,
): ConnectVerdict {
  const from = byName[fromTool];
  const to = byName[toTool];
  const outs = from?.declared_outputs ?? [];
  const ins = to?.declared_inputs ?? [];
  // `satisfies` is pure string logic, so the table is not consulted per pair;
  // an empty one is the signal that `/api/artifact-types` has not answered
  // yet, and answering "no" off half-loaded data would block valid edges.
  if (outs.length === 0 || ins.length === 0 || Object.keys(types).length === 0) {
    return { ok: isConnectionAllowed(fromTool, toTool) };
  }

  for (const o of outs) {
    for (const i of ins) {
      if (satisfies(o.type, i.type)) {
        return { ok: true, via: { output_type: o.type, slot: i.role } };
      }
    }
  }

  const fromLabel = from?.label ?? fromTool;
  const toLabel = to?.label ?? toTool;
  const sep = t("common.listSeparator");
  const give = [...new Set(outs.map((o) => o.type))].join(sep);
  const want = [...new Set(ins.map((i) => i.type))].join(sep);
  return {
    ok: false,
    reason: t("workbench.typeMismatch", {
      from: fromLabel,
      give,
      to: toLabel,
      want,
    }),
  };
}
