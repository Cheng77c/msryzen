// Bottom-up DAG connection rules. The JSON file is the single source used by
// both this browser validator and topdown_agent/service/connection_rules.py.

import type { Translator } from "@/i18n";
import connectionSchema from "../../../../../../../topdown_agent/schemas/dag-connections.json";
import type { Edge as BuEdge } from "../lib/nodeFromTool";
import { registryCache } from "../../../../../lib/tool-registry/registry";

type ConnectionSchema = {
  schema_version: number;
  bottom_up_tools: string[];
  rules: Record<string, string[]>;
};

const schema = connectionSchema as ConnectionSchema;
if (schema.schema_version !== 1) {
  throw new Error(
    `Unsupported DAG connection schema: ${schema.schema_version}`,
  );
}

export const BU_TOOLS = schema.bottom_up_tools as readonly string[];
export const BU_CONNECTION_RULES = schema.rules as Record<
  string,
  readonly string[]
>;
const RULE_TOOLS = new Set(BU_TOOLS);

/** Between two tools the rules file lists, its rules decide. A tool it does
 *  not list but the runtime registry knows (a workspace pack) may connect to
 *  any known tool — the backend preflight has the final say (design §7.5).
 *  Ids neither knows stay rejected. */
export function isConnectionAllowed(fromTool: string, toTool: string): boolean {
  if (RULE_TOOLS.has(fromTool) && RULE_TOOLS.has(toTool)) {
    return BU_CONNECTION_RULES[fromTool]?.includes(toTool) ?? false;
  }
  const known = (t: string) => RULE_TOOLS.has(t) || registryCache.byName[t] !== undefined;
  return known(fromTool) && known(toTool);
}

export function wouldCreateCycle(
  edges: readonly BuEdge[],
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
  fromTool: string,
  toTool: string,
  flags: { isSelf: boolean; isDuplicate: boolean; isCycle: boolean },
  labelOf: (tool: string) => string,
  t: Translator,
): ConnectionRejection {
  const from = labelOf(fromTool);
  const to = labelOf(toTool);
  if (flags.isSelf) {
    return { message: t("connect.self", { from }) };
  }
  if (flags.isDuplicate) {
    return { message: t("connect.duplicate", { from, to }) };
  }
  if (flags.isCycle) {
    return { message: t("connect.cycle", { from, to }) };
  }
  const allowed = BU_CONNECTION_RULES[fromTool] ?? [];
  if (allowed.length === 0) {
    return { message: t("connect.terminal", { from }) };
  }
  return {
    message: t("connect.incompatible", { from, to }),
    suggestion: t("connect.suggestion", {
      from,
      allowed: allowed.map(labelOf).join(t("common.listSeparator")),
    }),
  };
}
