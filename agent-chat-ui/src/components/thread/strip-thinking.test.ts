import { describe, expect, it } from "vitest";
import { stripLeadingThinking } from "./utils";

describe("stripLeadingThinking", () => {
  it("drops a closed leading block and keeps the body", () => {
    expect(stripLeadingThinking("<thinking>**a**</thinking>\n正文")).toBe("正文");
    expect(stripLeadingThinking("<thinking>**a**</thinking>")).toBe("");
  });
  it("shows nothing while the leading block is still streaming", () => {
    expect(stripLeadingThinking("<thinking>**a** still", true)).toBe("");
    expect(stripLeadingThinking("<thinking>", true)).toBe("");
  });
  it("after the stream ends an unclosed block keeps its text, minus the tag", () => {
    expect(stripLeadingThinking("<thinking>**a** still")).toBe("**a** still");
  });
  it("matches case-insensitively and with inner spaces", () => {
    expect(stripLeadingThinking("<THINKING >x</ Thinking>正文")).toBe("正文");
    expect(stripLeadingThinking("< thinking >x</thinking>正文")).toBe("正文");
  });
  it("leaves quoted or fenced tags and plain text alone", () => {
    const q = "标签写法：<thinking>x</thinking>，不要输出";
    const f = "```\n<thinking>x</thinking>\n```\n示例";
    expect(stripLeadingThinking(q)).toBe(q);
    expect(stripLeadingThinking(f)).toBe(f);
    expect(stripLeadingThinking("普通")).toBe("普通");
  });
});
