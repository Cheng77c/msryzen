import { readFileSync } from "node:fs";
import { join } from "node:path";

import { describe, expect, it } from "vitest";

const read = (name: string) => readFileSync(join(__dirname, name), "utf8");

describe("follow-up guards from X-QN4 review", () => {
  it("keeps Composer.tsx within the 600-line cap and free of squashed multi-prop lines", () => {
    const lines = read("Composer.tsx").split("\n");
    expect(lines.length).toBeLessThanOrEqual(600);
    expect(lines.filter((l) => /^\s*handleCancel, lastSentId,$/.test(l))).toEqual([]);
    expect(lines.filter((l) => /handleCancel: \(\) => void; lastSentId/.test(l))).toEqual([]);
  });

  it("SubmitDraft does not carry the unread goalObjective copy", () => {
    const src = read("useChatSubmit.ts");
    const draft = src.slice(src.indexOf("type SubmitDraft"), src.indexOf("type PendingSubmit"));
    expect(draft).not.toContain("goalObjective");
  });
});
