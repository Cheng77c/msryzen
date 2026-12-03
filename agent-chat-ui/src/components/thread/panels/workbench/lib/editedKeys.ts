import { sameValue } from "./staleness";

/** The keys of `next` the user changed relative to `before`: added, removed, or different in
 *  value. Written for the graph-document PUT's `edited_keys`. */
export function editedKeysOf(
  before: Record<string, unknown>,
  next: Record<string, unknown>,
): string[] {
  return [...new Set([...Object.keys(before), ...Object.keys(next)])].filter(
    (k) => !(k in before) || !(k in next) || !sameValue(before[k], next[k]),
  );
}
