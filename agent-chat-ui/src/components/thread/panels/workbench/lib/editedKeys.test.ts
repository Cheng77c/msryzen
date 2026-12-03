import { describe, expect, it } from "vitest";

import { editedKeysOf } from "./editedKeys";

describe("editedKeysOf", () => {
  it("lists a changed, an added and a removed key", () => {
    expect(editedKeysOf({ a: 1, b: 2 }, { a: 5, c: 3 }).sort()).toEqual(["a", "b", "c"]);
  });

  it("does not list an untouched array or object that is a new copy with the same content", () => {
    const before = { mods: ["Oxidation", "Acetyl"], opts: { x: 1, y: [1, 2] }, n: 1 };
    const next = { mods: ["Oxidation", "Acetyl"], opts: { y: [1, 2], x: 1 }, n: 2 };
    expect(editedKeysOf(before, next)).toEqual(["n"]);
  });

  it("lists an array whose content changed", () => {
    expect(editedKeysOf({ mods: ["a"] }, { mods: ["a", "b"] })).toEqual(["mods"]);
  });
});
