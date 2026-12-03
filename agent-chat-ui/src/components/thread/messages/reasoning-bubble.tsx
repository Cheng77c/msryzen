import { useEffect, useRef, useState } from "react";
import { Clock, CheckCircle2, ChevronDown } from "lucide-react";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";

interface ReasoningBubbleProps {
  reasoning: string;
  isStreaming?: boolean;
}

// When the body is too long, truncate it and offer "Show more". The threshold
// is measured in rendered paragraphs — simple and predictable.
const PREVIEW_PARAGRAPHS = 3;

export function ReasoningBubble({
  reasoning,
  isStreaming = false,
}: ReasoningBubbleProps) {
  // Master toggle. Initial state expands during streaming so users can follow
  // along; collapses afterwards. A user click marks the toggle as
  // "user-controlled", after which we stop auto-collapsing on stream end —
  // their explicit intent wins.
  const t = useT();
  const [isExpanded, setIsExpanded] = useState(isStreaming);
  const userToggledRef = useRef(false);
  const prevStreamingRef = useRef(isStreaming);

  useEffect(() => {
    // Auto-collapse on the streaming → idle transition unless the user has
    // explicitly toggled the bubble themselves.
    if (prevStreamingRef.current && !isStreaming && !userToggledRef.current) {
      setIsExpanded(false);
    }
    prevStreamingRef.current = isStreaming;
  }, [isStreaming]);

  const handleToggle = () => {
    userToggledRef.current = true;
    setIsExpanded((v) => !v);
  };

  // Inner toggle: within the expanded block, show full body vs. preview.
  const [showAll, setShowAll] = useState(false);

  const trimmed = reasoning.replace(/\s+$/, "");
  const paragraphs = trimmed.split(/\n{2,}|\n/).filter((p) => p.length > 0);
  const firstLine = paragraphs[0] ?? "";
  const rest = paragraphs.slice(1);

  const needsShowMore = rest.length > PREVIEW_PARAGRAPHS;
  const visibleRest = showAll || isStreaming ? rest : rest.slice(0, PREVIEW_PARAGRAPHS);

  const title = isStreaming ? t("message.thinking") : t("message.thoughts");

  return (
    <div className="my-0.5 text-[14px] leading-[1.6] text-fg-muted">
      {/* Master toggle — always visible at the top */}
      <button
        type="button"
        onClick={handleToggle}
        aria-expanded={isExpanded}
        className={cn(
          "inline-flex items-center gap-1.5 font-sans",
          "text-fg-subtle hover:text-secondary-foreground",
          "transition-colors",
        )}
      >
        <span className={cn(isStreaming && "thinking-shimmer")}>{title}</span>
        <ChevronDown
          className={cn(
            "h-3.5 w-3.5 transition-transform",
            !isExpanded && "-rotate-90",
          )}
          strokeWidth={1.5}
        />
      </button>

      {/* Body — only when expanded */}
      {isExpanded && (
        <div className="mt-2">
          {/* First line: Clock icon + summary sentence */}
          <div className="flex items-start gap-3">
            <Clock
              className={cn(
                "h-[18px] w-[18px] shrink-0 mt-[3px] text-fg-subtle",
                isStreaming && "animate-pulse",
              )}
              strokeWidth={1.5}
            />
            <span className="font-sans text-secondary-foreground">
              {firstLine}
            </span>
          </div>

          {/* Rail + remaining paragraphs. No per-character fade — the gradient
              was recomputing relative to the paragraph bounds on every token
              arrival, producing a visible brightness jitter. Instead we show a
              small pulsing cursor at the tail while streaming. */}
          {visibleRest.length > 0 && (
            <div className="mt-2 ml-[8px] border-l border-line-strong pl-5 space-y-3">
              {visibleRest.map((p, i) => {
                const isLast = i === visibleRest.length - 1;
                return (
                  <p key={i} className="font-sans whitespace-pre-wrap">
                    {p}
                    {isStreaming && isLast && (
                      <span
                        className="ml-0.5 inline-block h-[0.9em] w-[2px] -mb-[2px] bg-current align-baseline animate-pulse"
                        aria-hidden
                      />
                    )}
                  </p>
                );
              })}

              {/* Inner "Show more / 收起" — only after streaming, when we're
                  truncating. During streaming we show all paragraphs so the
                  user can follow along live. */}
              {!isStreaming && needsShowMore && (
                <button
                  type="button"
                  onClick={() => setShowAll((v) => !v)}
                  className={cn(
                    "text-[14px] font-sans",
                    "text-fg-subtle hover:text-secondary-foreground",
                    "transition-colors",
                  )}
                >
                  {showAll ? t("common.collapse") : t("reasoning.showMore")}
                </button>
              )}
            </div>
          )}

          {/* Done marker once streaming has completed */}
          {!isStreaming && (
            <div className="mt-3 flex items-center gap-3">
              <CheckCircle2
                className="h-[18px] w-[18px] shrink-0 text-fg-subtle"
                strokeWidth={1.5}
              />
              <span className="font-sans text-secondary-foreground">
                {t("reasoning.done")}
              </span>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
