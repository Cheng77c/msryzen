import { describe, expect, it } from "vitest";

import {
  findMentionAtCaret,
  insertSkillMention,
  rankSkills,
  type SkillEntry,
} from "./skill-mentions";

const skills: SkillEntry[] = [
  { name: "toppic", description: "TopPIC metrics", scope: "seed", implicit: true },
  { name: "topfd", description: "TopFD deconvolution", scope: "seed", implicit: true },
  { name: "ptm", description: "mass shift rules for toppic", scope: "seed", implicit: true },
  { name: "result-analysis", description: "default report", scope: "seed", implicit: true },
];

describe("findMentionAtCaret", () => {
  it("finds a mention at the start of the message", () => {
    expect(findMentionAtCaret("/top", 4)).toEqual({ start: 0, end: 4, query: "top" });
  });

  it("finds one after whitespace, and the codex-style $ form", () => {
    expect(findMentionAtCaret("帮我 /res", 7)?.query).toBe("res");
    expect(findMentionAtCaret("use $top", 8)?.query).toBe("top");
  });

  it("opens on a bare slash so the user can browse", () => {
    expect(findMentionAtCaret("/", 1)).toEqual({ start: 0, end: 1, query: "" });
  });

  it("ignores slashes inside paths and words", () => {
    expect(findMentionAtCaret("/data/top", 9)).toBeNull();
    expect(findMentionAtCaret("a/top", 5)).toBeNull();
    expect(findMentionAtCaret("hello", 5)).toBeNull();
  });
});

describe("rankSkills", () => {
  it("puts name prefixes before substrings before description hits", () => {
    expect(rankSkills(skills, "top").map((s) => s.name)).toEqual(["topfd", "toppic", "ptm"]);
    expect(rankSkills(skills, "analysis").map((s) => s.name)).toEqual(["result-analysis"]);
  });

  it("lists everything, alphabetically, for an empty query", () => {
    expect(rankSkills(skills, "").map((s) => s.name)).toEqual([
      "ptm", "result-analysis", "topfd", "toppic",
    ]);
  });

  it("caps the list", () => {
    expect(rankSkills(skills, "", 2)).toHaveLength(2);
  });
});

describe("insertSkillMention", () => {
  it("replaces the typed token and leaves a space after it", () => {
    const m = findMentionAtCaret("请 /top 解读", 6)!;
    expect(insertSkillMention("请 /top 解读", m, "toppic")).toEqual({
      value: "请 /toppic 解读",
      caret: 9,
    });
  });

  it("normalises $ to / and adds a trailing space at the end", () => {
    const m = findMentionAtCaret("$top", 4)!;
    expect(insertSkillMention("$top", m, "toppic")).toEqual({ value: "/toppic ", caret: 8 });
  });
});
