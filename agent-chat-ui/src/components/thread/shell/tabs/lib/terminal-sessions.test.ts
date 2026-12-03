/**
 * 会话复原。样本全部按 `agent/tools/terminal.py` 的真实返回拼：
 * `_render()` 的头是 `[terminal <id> …]`（英文前缀），`_exit_note()` 另起一行，
 * 错误是 `Error: …` 开头的纯文本。
 */
import type { Message } from "@langchain/langgraph-sdk";
import { describe, expect, it } from "vitest";

import { deriveTerminalSessions, mergeTerminalMessages } from "./terminal-sessions";

let seq = 0;

function call(args: Record<string, unknown>, id = `c${(seq += 1)}`): Message {
  return {
    id: `ai-${id}`,
    type: "ai",
    content: "",
    tool_calls: [{ name: "terminal", args, id, type: "tool_call" }],
  } as unknown as Message;
}

function result(content: string, id: string): Message {
  return {
    id: `tool-${id}`,
    type: "tool",
    name: "terminal",
    tool_call_id: id,
    content,
  } as unknown as Message;
}

describe("deriveTerminalSessions", () => {
  it("open 的结果头里带会话 id 与命令", () => {
    const messages = [
      call({ action: "open", command: "python3 -i" }, "c1"),
      result("[terminal t-ab12cd34 已启动: python3 -i]\n>>> ", "c1"),
    ];
    const [session] = deriveTerminalSessions(messages);
    expect(session.sessionId).toBe("t-ab12cd34");
    expect(session.command).toBe("python3 -i");
    expect(session.state).toBe("open");
    expect(session.lines.join("\n")).toContain(">>> ");
  });

  it("同一个会话的多轮 write / read 接在一起，顺序不乱", () => {
    const messages = [
      call({ action: "open", command: "bash" }, "c1"),
      result("[terminal t-aaaa1111 已启动: bash]\n$ ", "c1"),
      call({ action: "write", session_id: "t-aaaa1111", text: "echo hi" }, "c2"),
      result("[terminal t-aaaa1111]\nhi\n$ ", "c2"),
      call({ action: "read", session_id: "t-aaaa1111" }, "c3"),
      result("[terminal t-aaaa1111]\n$ ", "c3"),
    ];
    const sessions = deriveTerminalSessions(messages);
    expect(sessions).toHaveLength(1);
    expect(sessions[0].lines.filter((l) => l === "hi")).toHaveLength(1);
    expect(sessions[0].lines.join("\n").indexOf("hi")).toBeGreaterThan(
      sessions[0].lines.join("\n").indexOf("已启动"),
    );
  });

  it("多个会话各归各的，最近用过的排在前面", () => {
    const messages = [
      call({ action: "open", command: "bash" }, "c1"),
      result("[terminal t-1111aaaa 已启动: bash]\n$ ", "c1"),
      call({ action: "open", command: "sqlite3 x.db" }, "c2"),
      result("[terminal t-2222bbbb 已启动: sqlite3 x.db]\nsqlite> ", "c2"),
      call({ action: "write", session_id: "t-1111aaaa", text: "ls" }, "c3"),
      result("[terminal t-1111aaaa]\na.txt\n$ ", "c3"),
    ];
    const sessions = deriveTerminalSessions(messages);
    expect(sessions.map((s) => s.sessionId)).toEqual([
      "t-1111aaaa",
      "t-2222bbbb",
    ]);
    expect(sessions[1].command).toBe("sqlite3 x.db");
    // 串味检查：第二个会话里不该出现第一个会话的输出。
    expect(sessions[1].lines.join("\n")).not.toContain("a.txt");
  });

  it("close 调用过就是已关闭", () => {
    const messages = [
      call({ action: "open", command: "bash" }, "c1"),
      result("[terminal t-aaaa1111 已启动: bash]\n$ ", "c1"),
      call({ action: "close", session_id: "t-aaaa1111" }, "c2"),
      result("[terminal t-aaaa1111 已关闭（退出码 0）]", "c2"),
    ];
    expect(deriveTerminalSessions(messages)[0].state).toBe("closed");
  });

  it("末行是退出注记就是命令已退出 —— 判据是形状不是提示语", () => {
    const messages = [
      call({ action: "open", command: "echo hi" }, "c1"),
      result(
        "[terminal t-aaaa1111 已启动: echo hi]\nhi\n[会话 t-aaaa1111 中的命令已退出，退出码 0]",
        "c1",
      ),
    ];
    expect(deriveTerminalSessions(messages)[0].state).toBe("exited");
  });

  it("程序自己吐出一行以 [ 开头的文本，不会被当成退出注记", () => {
    const messages = [
      call({ action: "read", session_id: "t-aaaa1111" }, "c1"),
      // 末行是提示符，中间那行才是方括号开头的普通输出。
      result("[terminal t-aaaa1111]\n[INFO] t-aaaa1111 loaded\n$ ", "c1"),
    ];
    expect(deriveTerminalSessions(messages)[0].state).toBe("open");
  });

  it("已关闭不会被后来的退出注记改回去", () => {
    const messages = [
      call({ action: "close", session_id: "t-aaaa1111" }, "c1"),
      result("[terminal t-aaaa1111 已关闭（退出码 0）]", "c1"),
      call({ action: "read", session_id: "t-aaaa1111" }, "c2"),
      result("[会话 t-aaaa1111 中的命令已退出，退出码 0]", "c2"),
    ];
    expect(deriveTerminalSessions(messages)[0].state).toBe("closed");
  });

  it("write 到一个不存在的会话：正文里没有头，靠调用参数归位", () => {
    const messages = [
      call({ action: "write", session_id: "t-dead0000", text: "ls" }, "c1"),
      result("Error: 没有会话 't-dead0000'（可能已关闭、已因空闲回收）。", "c1"),
    ];
    const [session] = deriveTerminalSessions(messages);
    expect(session.sessionId).toBe("t-dead0000");
    expect(session.lines.join("")).toContain("Error:");
  });

  it("open 自己失败（既没有头也没有 session_id）不产生幽灵会话", () => {
    const messages = [
      call({ action: "open", command: "rm -rf /" }, "c1"),
      result("Error: the bash rules refuse this command, and the terminal …", "c1"),
    ];
    expect(deriveTerminalSessions(messages)).toEqual([]);
  });

  it("别的工具与普通消息一概不碰", () => {
    const messages = [
      { id: "h", type: "human", content: "跑一下" },
      {
        id: "ai",
        type: "ai",
        content: "",
        tool_calls: [{ name: "bash", args: { command: "ls" }, id: "b1", type: "tool_call" }],
      },
      { id: "t", type: "tool", name: "bash", tool_call_id: "b1", content: "a.txt" },
    ] as unknown as Message[];
    expect(deriveTerminalSessions(messages)).toEqual([]);
  });

  it("空消息流不抛", () => {
    expect(deriveTerminalSessions([])).toEqual([]);
  });
});

describe("mergeTerminalMessages", () => {
  const m = (id: string, content = "") => ({ id, type: "tool", content }) as unknown as Message;

  it("没有历史时原样返回直播", () => {
    const live = [m("a")];
    expect(mergeTerminalMessages([], live)).toBe(live);
  });

  it("历史在前，直播里的新消息在后，重复的按 id 以直播内容为准、位置不动", () => {
    const merged = mergeTerminalMessages([m("a", "old"), m("b")], [m("a", "new"), m("c")]);
    expect(merged.map((x) => x.id)).toEqual(["a", "b", "c"]);
    expect(merged[0].content).toBe("new");
  });

  it("没有 id 的消息无从归并，照单保留", () => {
    const anon = { type: "tool", content: "x" } as unknown as Message;
    expect(mergeTerminalMessages([anon], [anon])).toHaveLength(2);
  });
});
