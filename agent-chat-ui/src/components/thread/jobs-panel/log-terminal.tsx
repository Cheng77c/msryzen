"use client";

import React, {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { Check, Copy, ChevronDown } from "lucide-react";
import { cn } from "@/lib/utils";
import { LogSearchBar } from "./log-search-bar";

// ── Single-tool log terminal ─────────────────────────────────────────────────
interface LogTerminalProps {
  logs: string[];
  className?: string;
  /**
   * When true, the terminal flex-fills its parent (no own min/max height).
   * Requires the parent to be a flex column with a bounded height.
   */
  fill?: boolean;
}

export function LogTerminal({ logs, className, fill }: LogTerminalProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const [showJump, setShowJump] = useState(false);
  const [copied, setCopied] = useState(false);

  // Search state
  const [searchQuery, setSearchQuery] = useState("");
  const [currentMatch, setCurrentMatch] = useState(0);
  const [searchOpen, setSearchOpen] = useState(false);

  const matchIndices = useMemo(() => {
    if (!searchQuery) return [];
    const q = searchQuery.toLowerCase();
    return logs.reduce<number[]>((acc, line, i) => {
      if (line.toLowerCase().includes(q)) acc.push(i);
      return acc;
    }, []);
  }, [logs, searchQuery]);

  // Auto-scroll when logs change (only if already near bottom)
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const distFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    if (distFromBottom < 60) {
      bottomRef.current?.scrollIntoView({ behavior: "smooth" });
    }
  }, [logs]);

  const handleScroll = useCallback(() => {
    const el = containerRef.current;
    if (!el) return;
    const distFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    setShowJump(distFromBottom > 50);
  }, []);

  const jumpToBottom = () => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  const copyAll = () => {
    navigator.clipboard.writeText(logs.join("\n")).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    });
  };

  const handleSearchChange = (q: string) => {
    setSearchQuery(q);
    setCurrentMatch(0);
    setSearchOpen(!!q);
  };

  const handleNavigate = (direction: "up" | "down") => {
    if (matchIndices.length === 0) return;
    setCurrentMatch((prev) => {
      const next =
        direction === "down"
          ? (prev + 1) % matchIndices.length
          : (prev - 1 + matchIndices.length) % matchIndices.length;

      // Scroll to matched line
      const el = containerRef.current;
      if (el) {
        const lineEls = el.querySelectorAll<HTMLElement>("[data-line]");
        const targetLine = matchIndices[next];
        const target = lineEls[targetLine];
        if (target) target.scrollIntoView({ block: "center" });
      }
      return next;
    });
  };

  const highlightText = (line: string, idx: number) => {
    if (!searchQuery) return <span className="opacity-90">{line}</span>;
    const q = searchQuery.toLowerCase();
    const lower = line.toLowerCase();
    const pos = lower.indexOf(q);
    if (pos === -1) return <span className="opacity-70">{line}</span>;

    const isCurrentMatch =
      matchIndices[currentMatch] === idx && searchOpen;
    return (
      <span className="opacity-90">
        {line.slice(0, pos)}
        <mark
          className={cn(
            "px-0.5 rounded",
            isCurrentMatch
              ? "bg-yellow-400 text-zinc-900"
              : "bg-yellow-600/50 text-zinc-100",
          )}
        >
          {line.slice(pos, pos + q.length)}
        </mark>
        {line.slice(pos + q.length)}
      </span>
    );
  };

  if (logs.length === 0) {
    return (
      <div
        className={cn(
          "flex items-center justify-center text-xs text-muted-foreground bg-zinc-950 rounded-md",
          fill ? "flex-1 min-h-0" : "h-20",
        )}
      >
        Waiting for log output…
      </div>
    );
  }

  return (
    <div className={cn("relative", fill && "flex flex-col flex-1 min-h-0")}>
      <div className="flex items-center justify-between mb-1 flex-shrink-0">
        <LogSearchBar
          totalLines={logs.length}
          matchIndices={matchIndices}
          currentMatch={currentMatch}
          onSearchChange={handleSearchChange}
          onNavigate={handleNavigate}
          onClose={() => setSearchOpen(false)}
        />
        <button
          onClick={copyAll}
          title="Copy all logs"
          className="flex items-center gap-1 text-xs text-zinc-500 hover:text-zinc-300 transition-colors px-1.5 py-0.5 rounded hover:bg-zinc-800"
        >
          {copied ? (
            <Check className="size-3 text-green-400" />
          ) : (
            <Copy className="size-3" />
          )}
          <span className="hidden sm:inline">Copy</span>
        </button>
      </div>

      <div
        ref={containerRef}
        onScroll={handleScroll}
        className={cn(
          "font-mono text-xs leading-relaxed overflow-y-auto bg-zinc-950 text-zinc-200 rounded-md p-3 space-y-0.5",
          fill ? "flex-1 min-h-0" : "min-h-40 max-h-[40vh]",
          className,
        )}
      >
        {logs.map((line, i) => (
          <div
            key={i}
            data-line={i}
            className="whitespace-pre-wrap break-all"
          >
            {highlightText(line, i)}
          </div>
        ))}
        <div ref={bottomRef} />
      </div>

      {showJump && (
        <button
          onClick={jumpToBottom}
          className="absolute bottom-3 left-1/2 -translate-x-1/2 flex items-center gap-1 text-xs bg-zinc-700 text-zinc-200 hover:bg-zinc-600 px-2.5 py-1 rounded-full shadow-md transition-colors"
        >
          <ChevronDown className="size-3" /> Jump to bottom
        </button>
      )}
    </div>
  );
}

