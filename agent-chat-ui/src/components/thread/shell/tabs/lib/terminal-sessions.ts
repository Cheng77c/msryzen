/**
 * 从消息流里复原 agent 的终端会话。
 *
 * **为什么是消息流而不是端点**（实测，写在这里免得下一个人再找一遍）：
 * `agent/tools/terminal.py:133` 的 `_sessions` 是个纯进程内字典
 * （`thread_id → session_id → _Session`，里面装着 PTY 的 fd 与
 * `asyncio.subprocess.Process`），`topdown_agent/api/` 下没有任何一处引用它，
 * 该工具也**不发 CUSTOM 事件**（整个文件没有 `_emit`），返回的更不是信封而是
 * 纯文本。所以浏览器能拿到的全部关于终端的信息，就是聊天流里的工具调用参数与
 * 工具结果正文——卡里说的「m4-a 的会话状态」在前端够不着。
 *
 * **解析只认结构，不认提示语。** `_render()` 的前缀恒为 `[terminal <id> …]`
 * （英文，`terminal.py:255`），而 `_exit_note()` 那行是本地化文案。仓里的
 * `i18n/drift.test.ts` 又禁止 `src/**` 出现中文字面量。两条合起来，判据只能落在
 * 「首行是不是 `[terminal …]`」「末行是不是另一种方括号行」这类形状上——这恰好
 * 也比认中文更耐改：后端把提示语翻成英文时这里一行都不用动。
 */
import type { AIMessage, Message, ToolMessage } from "@langchain/langgraph-sdk";

/** 工具名。与 `build_terminal_tools` 注册的名字一致。也是懒加载历史时传给
 *  `GET /thread-messages?tool=` 的值。 */
export const TERMINAL_TOOL = "terminal";

/**
 * 把懒加载取回的历史（`/thread-messages?tool=terminal`）与直播消息并成一份。
 *
 * 位置以历史为准、内容以直播为准——直播那份永远更新（与 `useMessageWindow` 的
 * `mergeById` 同一条规矩）。直播里不在历史中的消息接在后面：历史是打开标签那一刻
 * 之前的全部，之后新来的只会在直播里。直播若是整条线程，里面与终端无关的消息
 * 会一并混进来，`deriveTerminalSessions` 本来就忽略它们。
 */
export function mergeTerminalMessages(history: Message[], live: Message[]): Message[] {
  if (history.length === 0) return live;
  const out: Message[] = [];
  const at = new Map<string, number>();
  for (const m of [...history, ...live]) {
    if (!m.id) {
      out.push(m);
      continue;
    }
    const seen = at.get(m.id);
    if (seen === undefined) {
      at.set(m.id, out.length);
      out.push(m);
    } else {
      out[seen] = m;
    }
  }
  return out;
}

/** `_render` 的前缀：`[terminal t-xxxxxxxx …]`。会话 id 由 `uuid4().hex[:8]` 来。 */
const HEADER = /^\[terminal\s+(t-[0-9a-f]+)\b/;

/**
 * `_exit_note()` 那一行：同样是方括号行、同样提到会话 id，但**不以 `terminal`
 * 开头**（它以本地化的「会话」起头）。只在**末行**上判定——`_render` 把退出
 * 注记放在最后，而程序自己的输出里出现一行以 `[` 开头的文本并不稀奇。
 */
const EXIT_NOTE = /^\[(?!terminal\b)[^\]]*\bt-[0-9a-f]+\b[^\]]*\]$/;

export type TerminalSessionState = "open" | "exited" | "closed";

export interface TerminalSession {
  sessionId: string;
  /** `action=open` 传的命令。没抓到就是空串。 */
  command: string;
  /** 交给 `LogTerminal` 的行。含 `[terminal …]` 这些头，它们是会话的分隔标记。 */
  lines: string[];
  state: TerminalSessionState;
  /** 最后一次出现在消息流里的位置。会话选择器按它排序，最近用过的在前。 */
  lastIndex: number;
}

type TerminalCall = {
  action?: unknown;
  command?: unknown;
  session_id?: unknown;
};

function callsById(messages: Message[]): Map<string, TerminalCall> {
  const out = new Map<string, TerminalCall>();
  for (const message of messages) {
    if (message.type !== "ai") continue;
    for (const call of (message as AIMessage).tool_calls ?? []) {
      if (call.name !== TERMINAL_TOOL || !call.id) continue;
      out.set(call.id, (call.args ?? {}) as TerminalCall);
    }
  }
  return out;
}

function text(message: ToolMessage): string {
  return typeof message.content === "string" ? message.content : "";
}

/**
 * 按出现顺序复原每个会话。
 *
 * 会话 id 优先从结果正文的头里取（那是后端真正分配的那个），取不到再退回调用
 * 参数里的 `session_id`——`open` 的参数里本来就没有 id，而失败的 `write`
 * （`Error: 没有会话 …`）正文里也没有头，两种情形各由一边兜住。
 */
export function deriveTerminalSessions(messages: Message[]): TerminalSession[] {
  const args = callsById(messages);
  const sessions = new Map<string, TerminalSession>();

  for (let index = 0; index < messages.length; index += 1) {
    const message = messages[index];
    if (message.type !== "tool") continue;
    const tool = message as ToolMessage;
    if (tool.name !== TERMINAL_TOOL) continue;

    const body = text(tool);
    const lines = body.split("\n");
    const call = (tool.tool_call_id ? args.get(tool.tool_call_id) : undefined) ?? {};

    const headerMatch = HEADER.exec(lines[0] ?? "");
    const fromArgs =
      typeof call.session_id === "string" ? call.session_id : undefined;
    const sessionId = headerMatch?.[1] ?? fromArgs;
    // 既没有头也没有 session_id：`action=open` 本身失败了（命令被规则拒绝、
    // 沙箱起不来）。这样的结果不属于任何会话，聊天流里已经显示过，不再重复。
    if (!sessionId) continue;

    const session: TerminalSession = sessions.get(sessionId) ?? {
      sessionId,
      command: "",
      lines: [],
      state: "open",
      lastIndex: index,
    };

    if (!session.command && typeof call.command === "string") {
      session.command = call.command;
    }
    session.lines.push(...lines);
    session.lastIndex = index;

    // 状态只从调用参数与形状来：`close` 调用过就是已关闭；末行是退出注记就是
    // 命令已退出。两者都没有就只能说「已开启」——会话此刻是否还活着，前端无从
    // 得知（见文件头）。
    const last = [...lines].reverse().find((line) => line.trim() !== "") ?? "";
    if (call.action === "close") {
      session.state = "closed";
    } else if (session.state !== "closed" && EXIT_NOTE.test(last.trim())) {
      session.state = "exited";
    }

    sessions.set(sessionId, session);
  }

  return [...sessions.values()].sort((a, b) => b.lastIndex - a.lastIndex);
}
