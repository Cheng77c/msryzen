"use client";

/**
 * `ui_block` 信封 → 组件。目录查表、ajv 校验，然后渲染；任何一步不成都落到
 * 降级卡，**绝不抛异常**（设计稿 §5.2 第 1 条）。
 *
 * 为什么降级而不是报错：agent 换了新组件名而前端还没跟上，是这条通道最常见的
 * 状态——两侧不同时发版就会发生。那时用户仍然应该看得到数据本身，而不是一块
 * 白屏或一条红色堆栈。
 */
import { useState } from "react";
import { ChevronRight } from "lucide-react";

import { useM10bT } from "@/i18n/m10b";
import { cn } from "@/lib/utils";

import {
  BLOCK_CATALOG,
  BLOCK_VERSION,
  isBlockComponentId,
  validateBlockProps,
  type BlockComponentId,
} from "./catalog";

/** 信封 `data` 的形状（设计稿 §5.2）。 */
export interface UiBlockData {
  block_version?: number;
  component?: string;
  props?: unknown;
}

/** `data` 看起来像不像一个 `ui_block` 的载荷。 */
export function isUiBlockData(value: unknown): value is UiBlockData {
  return (
    typeof value === "object" &&
    value !== null &&
    typeof (value as UiBlockData).component === "string"
  );
}

function FallbackCard({
  reason,
  raw,
  message,
}: {
  reason: string;
  raw: unknown;
  message?: string;
}) {
  const t = useM10bT();
  const [open, setOpen] = useState(false);
  return (
    <div
      data-testid="block-fallback"
      className="border-border bg-muted/30 rounded-lg border px-3 py-2"
    >
      <div className="text-foreground text-sm font-medium">
        {t("block.fallbackTitle")}
      </div>
      <p className="text-muted-foreground mt-0.5 text-xs">{reason}</p>
      {/* 信封的 `message` 是纯文本兜底（§5.2 第 2 条）：组件塌了它还在。 */}
      {message ? (
        <p className="text-foreground mt-1.5 text-sm whitespace-pre-wrap">
          {message}
        </p>
      ) : null}
      <button
        type="button"
        onClick={() => setOpen((prev) => !prev)}
        aria-expanded={open}
        className="text-muted-foreground hover:text-foreground mt-1.5 inline-flex items-center gap-1 text-[11px]"
      >
        <ChevronRight
          className={cn("size-3 transition-transform", open && "rotate-90")}
          aria-hidden
        />
        {t("block.rawToggle")}
      </button>
      {open ? (
        <pre className="bg-card mt-1.5 max-h-60 overflow-auto rounded-md border p-2 text-[11px] whitespace-pre-wrap">
          {safeStringify(raw)}
        </pre>
      ) : null}
    </div>
  );
}

/** `JSON.stringify` 遇到环会抛；原始结果来自 agent，不保证无环。 */
function safeStringify(value: unknown): string {
  try {
    return JSON.stringify(value, null, 2) ?? String(value);
  } catch {
    return String(value);
  }
}

/**
 * 渲染一个 `ui_block`。
 *
 * @param data    信封的 `data` 字段。
 * @param message 信封的 `message`，降级时作为纯文本兜底显示。
 */
export function RenderBlock({
  data,
  message,
}: {
  data: unknown;
  message?: string;
}) {
  const t = useM10bT();

  if (!isUiBlockData(data)) {
    return (
      <FallbackCard
        reason={t("block.fallbackInvalid")}
        raw={data}
        message={message}
      />
    );
  }

  const { component, props, block_version } = data;

  if (!isBlockComponentId(component)) {
    return (
      <FallbackCard
        reason={t("block.fallbackUnknown")}
        raw={data}
        message={message}
      />
    );
  }

  // 版本比前端新：字段语义可能已经变了，照旧渲染等于把新数据按老规矩解读。
  // 比前端旧则放行——老后端发的东西本来就是这个目录认识的形状。
  if (typeof block_version === "number" && block_version > BLOCK_VERSION) {
    return (
      <FallbackCard
        reason={t("block.fallbackUnknown")}
        raw={data}
        message={message}
      />
    );
  }

  const verdict = validateBlockProps(component, props ?? {});
  if (!verdict.ok) {
    return (
      <FallbackCard
        reason={`${t("block.fallbackInvalid")} ${verdict.errors.slice(0, 3).join("; ")}`}
        raw={data}
        message={message}
      />
    );
  }

  const def = BLOCK_CATALOG[component as BlockComponentId];
  // 校验已经保证了形状，这里的断言是把 ajv 的运行时结论接到类型系统上——
  // 目录的值类型按 id 分支，TypeScript 跟不到这一步。
  const Component = def.component as React.ComponentType<Record<string, unknown>>;
  // 外层挂一个统一锚点（每个组件自己还有 `block-<名字>`，不重名）：e2e 判定
  // 「这条结果走的是 ui_block 通道」不必知道具体是哪个组件。
  return (
    <div
      data-testid="ui-block"
      data-component={component}
    >
      <Component {...((props ?? {}) as Record<string, unknown>)} />
    </div>
  );
}
