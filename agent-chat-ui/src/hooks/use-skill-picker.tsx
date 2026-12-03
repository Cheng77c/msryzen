import {
  KeyboardEvent,
  ReactNode,
  SyntheticEvent,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";

import { SkillPickerMenu } from "@/components/thread/skill-picker-menu";
import {
  findMentionAtCaret,
  insertSkillMention,
  rankSkills,
  type SkillEntry,
} from "@/lib/skill-mentions";

// Offers the shipped skills while the user types `/name` in the chat box.
// Wire `textareaRef`, `onCaretChange` (onChange + onSelect) and let
// `handleKeyDown` run first in the textarea's onKeyDown: while the list is
// open it owns ↑ ↓ Enter Tab Esc, so Enter inserts a skill instead of sending.
export function useSkillPicker({
  value,
  setValue,
}: {
  value: string;
  setValue: (value: string) => void;
  /** Ignored: skills are the same in every workspace. ChatColumn still passes it. */
  workspace?: string | null;
}) {
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const [skills, setSkills] = useState<SkillEntry[]>([]);
  const [caret, setCaret] = useState<number | null>(null);
  const [highlight, setHighlight] = useState(0);
  const [dismissedFor, setDismissedFor] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    fetch("/api/skills", { cache: "no-store" })
      .then((r) => (r.ok ? r.json() : { skills: [] }))
      .then((data) => {
        if (!cancelled) setSkills(Array.isArray(data?.skills) ? data.skills : []);
      })
      .catch(() => {
        if (!cancelled) setSkills([]);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const mention = useMemo(
    () => (caret === null ? null : findMentionAtCaret(value, caret)),
    [value, caret],
  );
  const matches = useMemo(
    () => (mention ? rankSkills(skills, mention.query) : []),
    [skills, mention],
  );
  const open = mention !== null && matches.length > 0 && dismissedFor !== value;

  useEffect(() => {
    setHighlight(0);
  }, [mention?.query]);

  const choose = useCallback(
    (name: string) => {
      if (!mention) return;
      const next = insertSkillMention(value, mention, name);
      setValue(next.value);
      setCaret(next.caret);
      requestAnimationFrame(() => {
        const el = textareaRef.current;
        if (el) {
          el.focus();
          el.setSelectionRange(next.caret, next.caret);
        }
      });
    },
    [mention, value, setValue],
  );

  const handleKeyDown = useCallback(
    (e: KeyboardEvent<HTMLTextAreaElement>): boolean => {
      if (!open || e.nativeEvent.isComposing) return false;
      switch (e.key) {
        case "ArrowDown":
          e.preventDefault();
          setHighlight((h) => (h + 1) % matches.length);
          return true;
        case "ArrowUp":
          e.preventDefault();
          setHighlight((h) => (h - 1 + matches.length) % matches.length);
          return true;
        case "Enter":
        case "Tab":
          e.preventDefault();
          choose(matches[Math.min(highlight, matches.length - 1)].name);
          return true;
        case "Escape":
          e.preventDefault();
          setDismissedFor(value);
          return true;
        default:
          return false;
      }
    },
    [open, matches, highlight, choose, value],
  );

  const onCaretChange = useCallback((e: SyntheticEvent<HTMLTextAreaElement>) => {
    setCaret(e.currentTarget.selectionStart);
  }, []);

  const menu: ReactNode = open ? (
    <SkillPickerMenu
      skills={matches}
      highlight={highlight}
      onPick={choose}
      onHighlight={setHighlight}
    />
  ) : null;

  return { textareaRef, menu, handleKeyDown, onCaretChange, open };
}
