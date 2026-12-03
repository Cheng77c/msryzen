"use client";

import React, { useRef, useState } from "react";
import { Search, X, ChevronUp, ChevronDown } from "lucide-react";
import { cn } from "@/lib/utils";

interface LogSearchBarProps {
  totalLines: number;
  matchIndices: number[];
  currentMatch: number;
  onSearchChange: (query: string) => void;
  onNavigate: (direction: "up" | "down") => void;
  onClose: () => void;
}

export function LogSearchBar({
  totalLines,
  matchIndices,
  currentMatch,
  onSearchChange,
  onNavigate,
  onClose,
}: LogSearchBarProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [open, setOpen] = useState(false);
  const [value, setValue] = useState("");

  const handleOpen = () => {
    setOpen(true);
    setTimeout(() => inputRef.current?.focus(), 50);
  };

  const handleClose = () => {
    setOpen(false);
    setValue("");
    onSearchChange("");
    onClose();
  };

  const handleChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    setValue(e.target.value);
    onSearchChange(e.target.value);
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Escape") handleClose();
    if (e.key === "Enter") {
      if (e.shiftKey) {
        onNavigate("up");
      } else {
        onNavigate("down");
      }
    }
    if (e.key === "F3" || (e.key === "g" && e.metaKey)) {
      e.preventDefault();
      onNavigate("down");
    }
  };

  return (
    <div className="flex items-center gap-1 mb-1.5">
      {!open ? (
        <button
          onClick={handleOpen}
          title="Search logs"
          className="p-1 rounded text-zinc-400 hover:text-zinc-200 hover:bg-zinc-800 transition-colors"
        >
          <Search className="size-3.5" />
        </button>
      ) : (
        <div className="flex items-center gap-1 w-full bg-zinc-900 border border-zinc-700 rounded px-2 py-1">
          <Search className="size-3 text-zinc-500 shrink-0" />
          <input
            ref={inputRef}
            value={value}
            onChange={handleChange}
            onKeyDown={handleKeyDown}
            placeholder="Search logs…"
            className="flex-1 bg-transparent text-xs text-zinc-200 outline-none placeholder:text-zinc-500 min-w-0"
          />
          {value && (
            <span className="text-xs text-zinc-500 shrink-0 font-mono">
              {matchIndices.length > 0
                ? `${currentMatch + 1}/${matchIndices.length}`
                : "0/0"}
            </span>
          )}
          <button
            onClick={() => onNavigate("up")}
            disabled={matchIndices.length === 0}
            className={cn(
              "p-0.5 rounded transition-colors",
              matchIndices.length > 0
                ? "text-zinc-400 hover:text-zinc-200 hover:bg-zinc-800"
                : "text-zinc-700 cursor-not-allowed",
            )}
          >
            <ChevronUp className="size-3" />
          </button>
          <button
            onClick={() => onNavigate("down")}
            disabled={matchIndices.length === 0}
            className={cn(
              "p-0.5 rounded transition-colors",
              matchIndices.length > 0
                ? "text-zinc-400 hover:text-zinc-200 hover:bg-zinc-800"
                : "text-zinc-700 cursor-not-allowed",
            )}
          >
            <ChevronDown className="size-3" />
          </button>
          <button
            onClick={handleClose}
            className="p-0.5 rounded text-zinc-400 hover:text-zinc-200 hover:bg-zinc-800 transition-colors"
          >
            <X className="size-3" />
          </button>
        </div>
      )}
      {!open && (
        <span className="text-xs text-zinc-600 ml-1 font-mono">
          {totalLines} lines
        </span>
      )}
    </div>
  );
}
