// Type-checked wiring. An edge from -> to is allowed iff some type the
// upstream tool declares it produces satisfies one of the downstream tool's
// declared input slots — the exact same rule as backend `binding.can_connect`.

import {
  satisfies,
  type ArtifactTypeTable,
} from "@/lib/tool-registry/artifact-types";
import type { Translator } from "@/i18n";
import type { RegistryTool } from "@/lib/tool-registry/registry";

export type ConnectVerdict = {
  ok: boolean;
  /** Why not, in the user's language, naming both sides' types when available. */
  reason?: string;
  /** Which declared output satisfied which slot. Only set when `ok` is true. */
  via?: { output_type: string; slot: string };
};

export type EdgeLike = { from: string; to: string };

export function canConnect(
  fromTool: string,
  toTool: string,
  byName: Record<string, RegistryTool>,
  _types: ArtifactTypeTable,
  t: Translator,
): ConnectVerdict {
  void _types;
  const from = byName[fromTool];
  const to = byName[toTool];
  const outs = from?.declared_outputs ?? [];
  const ins = to?.declared_inputs ?? [];
  if (!from || !to) {
    return { ok: false };
  }
  const fromLabel = from.label ?? fromTool;
  const toLabel = to.label ?? toTool;
  if (outs.length === 0) {
    return { ok: false, reason: t("connect.terminal", { from: fromLabel }) };
  }
  if (ins.length === 0) {
    return {
      ok: false,
      reason: t("connect.incompatible", { from: fromLabel, to: toLabel }),
    };
  }

  const slotAccepts = (
    have: string,
    slot: { type: string; reject_types?: string[] },
  ): boolean =>
    satisfies(have, slot.type) &&
    !(slot.reject_types ?? []).some((bad) => satisfies(have, bad));

  for (const o of outs) {
    for (const i of ins) {
      if (slotAccepts(o.type, i)) {
        return { ok: true, via: { output_type: o.type, slot: i.role } };
      }
    }
  }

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

export function wouldCreateCycle(
  edges: readonly EdgeLike[],
  from: string,
  to: string,
): boolean {
  const adj = new Map<string, string[]>();
  for (const edge of edges) {
    const children = adj.get(edge.from) ?? [];
    children.push(edge.to);
    adj.set(edge.from, children);
  }
  const seen = new Set<string>();
  const stack = [to];
  while (stack.length > 0) {
    const current = stack.pop()!;
    if (current === from) return true;
    if (seen.has(current)) continue;
    seen.add(current);
    stack.push(...(adj.get(current) ?? []));
  }
  return false;
}

export interface ConnectionRejection {
  message: string;
  suggestion?: string;
}

export function describeConnectionRejection(
  from: string,
  to: string,
  flags: { isSelf: boolean; isDuplicate: boolean; isCycle: boolean },
  t: Translator,
): ConnectionRejection {
  if (flags.isSelf) {
    return { message: t("connect.self", { from }) };
  }
  if (flags.isDuplicate) {
    return { message: t("connect.duplicate", { from, to }) };
  }
  if (flags.isCycle) {
    return { message: t("connect.cycle", { from, to }) };
  }
  return { message: t("connect.incompatible", { from, to }) };
}
