import type { Message, ToolMessage } from "@langchain/langgraph-sdk";

import { getContentString } from "../../utils";
import { getArtifactDescriptor } from "./lib/collect-artifacts";
import type { ArtifactDescriptor } from "./ArtifactCard";

export type PresentedMessage = {
  message: Message;
  trailingArtifacts: ArtifactDescriptor[];
};

/**
 * Tool results arrive before the assistant's closing prose. Present artifacts
 * as attachments to that prose so the visible flow reads: response → artifact.
 *
 * One card per artifact per message: editing a report four times in a turn used
 * to leave four identical cards stacked under the same reply, with nothing to
 * say which was current. The newest version wins and keeps the first card's
 * place; the card itself shows which version it is. A report registered again
 * under a new id with the same title and kind counts as the same report.
 */
export function attachArtifactsToFollowingAssistant(
  messages: Message[],
): PresentedMessage[] {
  const attached = new Map<number, ArtifactDescriptor[]>();
  const deferredToolResults = new Set<number>();

  messages.forEach((message, index) => {
    if (message.type !== "tool") return;
    const artifact = getArtifactDescriptor(message as ToolMessage);
    if (!artifact) return;

    for (let target = index + 1; target < messages.length; target += 1) {
      const candidate = messages[target];
      if (candidate.type === "human") break;
      if (
        candidate.type === "ai" &&
        getContentString(candidate.content).trim().length > 0
      ) {
        const cards = [...(attached.get(target) ?? [])];
        // Same artifact, or a report registered again under a new id with the
        // same title (threads from before the backend versioned republished
        // files: the cai2019 BU reply carried ten identical report cards).
        const seen = cards.findIndex(
          (a) =>
            a.artifact_id === artifact.artifact_id ||
            (a.title === artifact.title && a.kind === artifact.kind),
        );
        // Messages are walked oldest first, so a later result is the newer
        // version of the same artifact.
        if (seen >= 0) cards[seen] = artifact;
        else cards.push(artifact);
        attached.set(target, cards);
        deferredToolResults.add(index);
        break;
      }
    }
  });

  return messages.flatMap((message, index) =>
    deferredToolResults.has(index)
      ? []
      : [
          {
            message,
            trailingArtifacts: attached.get(index) ?? [],
          },
        ],
  );
}
