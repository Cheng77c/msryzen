import type { Message, ToolMessage } from "@langchain/langgraph-sdk";

import type { ArtifactDescriptor } from "../ArtifactCard";

/**
 * 工具结果信封里的产物描述。从 `tool-calls.tsx` 挪到这里：产物卡片的切换菜单要读
 * 本线程的产物清单，而 `tool-calls.tsx` 自己引用产物卡片，留在那边会绕成循环依赖。
 */
export function getArtifactDescriptor(
  message: ToolMessage,
): ArtifactDescriptor | undefined {
  if (typeof message.content !== "string") return undefined;
  try {
    const parsed = JSON.parse(message.content);
    const artifact = parsed?.data as ArtifactDescriptor | undefined;
    return artifact?.artifact_id ? artifact : undefined;
  } catch {
    return undefined;
  }
}

/**
 * 本线程出现过的产物，按 artifact_id 去重，同 id 保留最新版本，按出现顺序排列。
 * 产物只在工具结果信封里出现，所以消息数组就是唯一来源。
 */
export function collectArtifacts(messages: Message[]): ArtifactDescriptor[] {
  const byId = new Map<string, ArtifactDescriptor>();
  for (const message of messages) {
    if (message.type !== "tool") continue;
    const artifact = getArtifactDescriptor(message as ToolMessage);
    if (!artifact) continue;
    const seen = byId.get(artifact.artifact_id);
    if (!seen || artifact.version >= seen.version) {
      byId.set(artifact.artifact_id, artifact);
    }
  }
  return Array.from(byId.values());
}
