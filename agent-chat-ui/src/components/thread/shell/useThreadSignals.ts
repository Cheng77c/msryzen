"use client";

import { useEffect } from "react";

import { useTreePoller, type PipelineTree } from "@/hooks/useTreePoller";
import { useStreamContext } from "@/providers/Stream";

/**
 * Thread pipeline trees plus registering each node for Stream provider log polling.
 */
export function useThreadTrees(threadId: string | null): PipelineTree[] {
  const stream = useStreamContext();
  const { trees } = useTreePoller(threadId);

  // Feed every tree node into the Stream provider so its log-polling loop
  // picks them up — drafts created directly via the tree panel have no
  // chat-side ToolMessage, so without this the Inspector's Logs tab would
  // show 0 lines even though the backend is happily tailing stdout.
  useEffect(() => {
    if (!stream.registerExternalNodes) return;
    const materialised: Array<{
      node_id: string;
      output_dir: string | null;
      status: string;
      tool: string | null;
      log_file: string | null;
    }> = [];
    for (const tree of trees) {
      for (const n of tree.nodes ?? []) {
        if (!n.output_dir) continue; // nothing to poll
        materialised.push({
          node_id: n.node_id,
          output_dir: n.output_dir,
          status: n.status,
          tool: n.tool ?? null,
          log_file: n.log_file ?? null,
        });
      }
    }
    if (materialised.length > 0) {
      stream.registerExternalNodes(materialised);
    }
    // Depend on the STABLE `registerExternalNodes` callback (useCallback([]) in
    // the provider), NOT the whole `stream` context value. `stream` is a fresh
    // object on every stream tick (it spreads `streamValue`), so listing it
    // here re-ran this effect on every render; the effect then calls back into
    // the provider's `setPolledNodeStates`, which re-renders the provider,
    // which mints a new `stream` … → "Maximum update depth exceeded" the
    // moment a submit starts streaming. Keying on the stable callback breaks
    // that loop while still re-running when `trees` actually changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps -- `stream` is intentionally excluded; depending on it is the bug being fixed.
  }, [trees, stream.registerExternalNodes]);

  return trees;
}
