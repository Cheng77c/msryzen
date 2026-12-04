import type { AIMessage, Message } from "@langchain/langgraph-sdk";

/**
 * Extracts a string summary from a message's content, supporting multimodal (text, image, file, etc.).
 * - If text is present, returns the joined text.
 * - If not, returns a label for the first non-text modality (e.g., 'Image', 'Other').
 * - If unknown, returns 'Multimodal message'.
 */
export function getContentString(content: Message["content"]): string {
  if (typeof content === "string") return content;
  const texts = content
    .filter((c): c is { type: "text"; text: string } => c.type === "text")
    .map((c) => c.text);
  return texts.join(" ");
}

/**
 * Hides a leading `<thinking>…</thinking>` reasoning block that some upstream
 * endpoints put into AI text.
 * Tag match is case-insensitive and tolerates inner spaces. An unclosed leading
 * block shows nothing while `streaming`; once the stream is over only the tag
 * itself is removed and the text kept. A tag later in the text stays.
 */
export function stripLeadingThinking(text: string, streaming = false): string {
  if (!/<\s*thinking\s*>/i.test(text)) return text;
  let out = text;
  for (;;) {
    const next = out.replace(
      /^\s*<\s*thinking\s*>[\s\S]*?<\s*\/\s*thinking\s*>\s*/i,
      "",
    );
    if (next === out) break;
    out = next;
  }
  if (/^\s*<\s*thinking\s*>/i.test(out)) {
    return streaming ? "" : out.replace(/^\s*<\s*thinking\s*>\s*/i, "");
  }
  return out;
}

/** AI 消息的推理文本：additional_kwargs.reasoning_content，或 reasoning 内容块。 */
export function getReasoningText(message: Message | undefined): string {
  if (!message || message.type !== "ai") return "";
  const ak = (message as AIMessage).additional_kwargs as
    | Record<string, unknown>
    | undefined;
  const rc = ak?.reasoning_content;
  if (typeof rc === "string") return rc;
  // Fallback: content_blocks form produced by standard LangChain output
  const content = (message as AIMessage).content;
  if (Array.isArray(content)) {
    return (content as unknown[])
      .filter(
        (b): b is { type: "reasoning"; reasoning: unknown } =>
          Boolean(
            b &&
              typeof b === "object" &&
              (b as { type?: unknown }).type === "reasoning" &&
              (b as { reasoning?: unknown }).reasoning,
          ),
      )
      .map((b) => String(b.reasoning))
      .join("");
  }
  return "";
}
