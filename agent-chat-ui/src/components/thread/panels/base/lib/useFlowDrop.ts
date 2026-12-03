// useFlowDrop — drag/drop handlers for BasePanel canvas.
//
// Reads two MIME types from the DataTransfer:
//   application/x-bu-tool     → drop a single tool (validated against acceptedTools)
//   application/x-bu-template → drop a saved template (no per-tool validation here;
//                               the template loader is expected to filter further)
//
// On a tool drop, the toolId is checked against plugin.acceptedTools. Rejected
// drops surface a toast and skip the caller callback so panels never receive
// off-whitelist tools.

"use client";

import { useCallback, type DragEvent } from "react";
import { toast } from "sonner";

export type DroppedItem =
  | { kind: "tool"; toolId: string; clientX: number; clientY: number }
  | { kind: "template"; templateId: string; clientX: number; clientY: number };

export interface FlowDropHandlers {
  onDragOver: (e: DragEvent) => void;
  onDrop: (e: DragEvent) => void;
}

export function useFlowDrop(
  acceptedTools: Set<string>,
  onItem?: (item: DroppedItem) => void,
): FlowDropHandlers {
  const onDragOver = useCallback((e: DragEvent) => {
    e.preventDefault();
    e.dataTransfer.dropEffect = "copy";
  }, []);

  const onDrop = useCallback(
    (e: DragEvent) => {
      e.preventDefault();
      const toolId = e.dataTransfer.getData("application/x-bu-tool");
      const templateId = e.dataTransfer.getData("application/x-bu-template");
      const clientX = e.clientX;
      const clientY = e.clientY;
      if (toolId) {
        if (!acceptedTools.has(toolId)) {
          toast.error(`Tool '${toolId}' not allowed in this panel`);
          return;
        }
        onItem?.({ kind: "tool", toolId, clientX, clientY });
      } else if (templateId) {
        onItem?.({ kind: "template", templateId, clientX, clientY });
      }
    },
    [acceptedTools, onItem],
  );

  return { onDragOver, onDrop };
}
