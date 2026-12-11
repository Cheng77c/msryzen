// `/skill-name` in the chat box. The backend recognises a named skill in the
// latest user message (`/name` or `$name`, at the start or after whitespace)
// and hands the agent that skill for the turn; these helpers drive the picker
// that appears while the user types one.

export type SkillEntry = {
  name: string;
  description: string;
  scope: string;
  implicit: boolean;
};

export type Mention = { start: number; end: number; query: string };

const NAME_CHAR = /[a-z0-9:-]/;

/** The `/name` token being typed at `caret`, or null if the caret is not in one.
 *  A slash inside a path (`/data/sample`) is not a mention. */
export function findMentionAtCaret(value: string, caret: number): Mention | null {
  if (caret < 1 || caret > value.length) return null;
  let i = caret;
  while (i > 0 && NAME_CHAR.test(value[i - 1])) i--;
  const sigilAt = i - 1;
  if (sigilAt < 0) return null;
  const sigil = value[sigilAt];
  if (sigil !== "/" && sigil !== "$") return null;
  if (sigilAt > 0 && !/\s/.test(value[sigilAt - 1])) return null;
  return { start: sigilAt, end: caret, query: value.slice(i, caret) };
}

/** Name-prefix matches first, then name substrings, then description hits. */
export function rankSkills(
  skills: SkillEntry[],
  query: string,
  limit = 8,
): SkillEntry[] {
  const q = query.toLowerCase();
  return skills
    .map((s) => {
      const name = s.name.toLowerCase();
      const rank =
        !q || name.startsWith(q)
          ? 0
          : name.includes(q)
            ? 1
            : s.description.toLowerCase().includes(q)
              ? 2
              : 3;
      return { s, rank };
    })
    .filter((x) => x.rank < 3)
    .sort((a, b) => a.rank - b.rank || a.s.name.localeCompare(b.s.name))
    .slice(0, limit)
    .map((x) => x.s);
}

/** Replace the typed token with `/name ` and return the caret after it. */
export function insertSkillMention(
  value: string,
  mention: Mention,
  name: string,
): { value: string; caret: number } {
  const before = value.slice(0, mention.start);
  const after = value.slice(mention.end);
  const token = `/${name}` + (/^\s/.test(after) ? "" : " ");
  return { value: before + token + after, caret: before.length + token.length };
}
