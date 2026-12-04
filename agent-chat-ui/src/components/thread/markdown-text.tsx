"use client";

import "./markdown-styles.css";

import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import { FC, memo, useState, useEffect, useLayoutEffect, useRef } from "react";
import { CheckIcon, CopyIcon } from "lucide-react";

import { TooltipIconButton } from "@/components/thread/tooltip-icon-button";
import { useT } from "@/i18n";
import { resolveArtifactUrl } from "@/components/thread/messages/artifacts/lib/artifact-url";
import { cn } from "@/lib/utils";

import { FileChip } from "./chat/FileChip";
import { looksLikeFile } from "./chat/file-open-context";

interface CodeHeaderProps {
  language?: string;
  code: string;
}

const useCopyToClipboard = ({
  copiedDuration = 3000,
}: {
  copiedDuration?: number;
} = {}) => {
  const [isCopied, setIsCopied] = useState<boolean>(false);

  const copyToClipboard = (value: string) => {
    if (!value) return;

    navigator.clipboard.writeText(value).then(() => {
      setIsCopied(true);
      setTimeout(() => setIsCopied(false), copiedDuration);
    });
  };

  return { isCopied, copyToClipboard };
};

const CodeHeader: FC<CodeHeaderProps> = ({ language, code }) => {
  const t = useT();
  const { isCopied, copyToClipboard } = useCopyToClipboard();
  const onCopy = () => {
    if (!code || isCopied) return;
    copyToClipboard(code);
  };

  return (
    <div className="flex items-center justify-between gap-4 rounded-t-lg border-b border-line-strong bg-muted px-4 py-2 text-sm font-medium text-fg-subtle">
      <span className="lowercase [&>span]:text-xs">{language}</span>
      <TooltipIconButton
        tooltip={t("msg.copy")}
        onClick={onCopy}
      >
        {!isCopied && <CopyIcon />}
        {isCopied && <CheckIcon />}
      </TooltipIconButton>
    </div>
  );
};

const NUMERIC_CELL = /^[-+−]?\s*[\d][\d,\s]*(?:\.\d+)?(?:[eE][-+−]?\d+)?\s*%?$/;

/**
 * markdown 表格：1px 边框、圆角、表头浅灰。整列都是数字的列（表头与数据一起）右对齐并用
 * 等宽数字——渲染后按 DOM 判断，因为列内容只有渲染出来才知道。
 */
function MarkdownTable({ className, ...props }: { className?: string }) {
  const ref = useRef<HTMLTableElement>(null);
  useLayoutEffect(() => {
    const table = ref.current;
    if (!table) return;
    const rows = Array.from(table.tBodies[0]?.rows ?? []);
    const head = table.tHead?.rows[0];
    const cols = head?.cells.length ?? rows[0]?.cells.length ?? 0;
    for (let c = 0; c < cols; c++) {
      const cells = rows.map((r) => r.cells[c]).filter(Boolean);
      const numeric =
        cells.length > 0 &&
        cells.every((cell) => NUMERIC_CELL.test((cell.textContent ?? "").trim()));
      const targets = [head?.cells[c], ...cells].filter(
        (el): el is HTMLTableCellElement => !!el,
      );
      for (const el of targets) {
        el.classList.toggle("text-right", numeric);
        el.classList.toggle("tabular-nums", numeric);
        el.classList.toggle("font-mono", numeric && el.tagName === "TD");
      }
    }
  });
  return (
    // 表格比聊天列宽时自己横滚。不包这一层的话，表格的 min-content 宽会把整条
    // 聊天列顶出横向滚动条，正文跟着被裁（Task 0 复现里的第二个溢出源）。
    <div className="my-4 max-w-full overflow-x-auto rounded-[14px] border border-line">
      <table
        ref={ref}
        className={cn("w-full border-separate border-spacing-0", className)}
        {...props}
      />
    </div>
  );
}

const defaultComponents: Components = {
  h1: ({ className, ...props }: { className?: string }) => (
    <h1 className={cn("mt-6 mb-3 scroll-m-20 text-xl font-semibold first:mt-0 last:mb-0", className)} {...props} />
  ),
  h2: ({ className, ...props }: { className?: string }) => (
    <h2 className={cn("mt-6 mb-3 scroll-m-20 text-lg font-semibold first:mt-0 last:mb-0", className)} {...props} />
  ),
  h3: ({ className, ...props }: { className?: string }) => (
    <h3 className={cn("mt-5 mb-2 scroll-m-20 text-base font-semibold first:mt-0 last:mb-0", className)} {...props} />
  ),
  h4: ({ className, ...props }: { className?: string }) => (
    <h4 className={cn("mt-4 mb-2 scroll-m-20 text-sm font-semibold first:mt-0 last:mb-0", className)} {...props} />
  ),
  h5: ({ className, ...props }: { className?: string }) => (
    <h5 className={cn("my-3 text-sm font-semibold first:mt-0 last:mb-0", className)} {...props} />
  ),
  h6: ({ className, ...props }: { className?: string }) => (
    <h6 className={cn("my-3 text-sm font-semibold first:mt-0 last:mb-0", className)} {...props} />
  ),
  p: ({ className, ...props }: { className?: string }) => (
    <p className={cn("my-3 leading-[1.7] first:mt-0 last:mb-0", className)} {...props} />
  ),
  // A reply that links an artifact by its backend path (`/artifacts/<id>?…`)
  // resolves it as the artifact card does; left as is, the link pointed at
  // the frontend's own origin and 404ed.
  a: ({ className, href, ...props }: { className?: string; href?: string }) => (
    <a
      className={cn("text-foreground font-medium underline underline-offset-4 hover:decoration-2", className)}
      href={href?.startsWith("/artifacts/") ? resolveArtifactUrl(href) : href}
      {...props}
    />
  ),
  blockquote: ({ className, ...props }: { className?: string }) => (
    <blockquote className={cn("border-l-2 pl-6 italic", className)} {...props} />
  ),
  ul: ({ className, ...props }: { className?: string }) => (
    <ul className={cn("my-3 ml-6 list-disc [&>li]:mt-1.5", className)} {...props} />
  ),
  ol: ({ className, ...props }: { className?: string }) => (
    <ol className={cn("my-3 ml-6 list-decimal [&>li]:mt-1.5", className)} {...props} />
  ),
  hr: ({ className, ...props }: { className?: string }) => (
    <hr className={cn("my-5 border-b", className)} {...props} />
  ),
  table: ({ className, ...props }: { className?: string }) => (
    <MarkdownTable className={className} {...props} />
  ),
  th: ({ className, ...props }: { className?: string }) => (
    <th className={cn("border-b border-line bg-surface-2 px-4 py-2.5 text-left text-[13px] font-medium whitespace-nowrap text-fg-subtle [&[align=center]]:text-center [&[align=right]]:text-right", className)} {...props} />
  ),
  td: ({ className, ...props }: { className?: string }) => (
    <td className={cn("border-b border-line/70 px-4 py-2.5 text-left align-middle text-sm [&[align=center]]:text-center [&[align=right]]:text-right", className)} {...props} />
  ),
  tr: ({ className, ...props }: { className?: string }) => (
    <tr className={cn("m-0 p-0 transition-colors hover:bg-surface-2/60 [&:last-child>td]:border-b-0", className)} {...props} />
  ),
  sup: ({ className, ...props }: { className?: string }) => (
    <sup className={cn("[&>a]:text-xs [&>a]:no-underline", className)} {...props} />
  ),
  pre: ({ className, ...props }: { className?: string }) => (
    <pre className={cn("max-w-full overflow-x-auto rounded-md border border-line bg-surface-2 p-0 text-foreground", className)} {...props} />
  ),
  code: ({
    className,
    children,
    ...props
  }: {
    className?: string;
    children?: React.ReactNode;
  }) => {
    const match = /language-(\w+)/.exec(className || "");

    if (match) {
      const language = match[1];
      const code = String(children).replace(/\n$/, "");

      return (
        <>
          <CodeHeader language={language} code={code} />
          <div className="overflow-x-auto p-4">
            <code className={cn("text-sm", className)} {...props}>
              {children}
            </code>
          </div>
        </>
      );
    }

    const text = typeof children === "string" ? children : "";
    if (text && looksLikeFile(text)) return <FileChip path={text.trim()} inline />;

    return (
      <code
        className={cn(
          // break-all + overflow-wrap:anywhere keeps long unbroken tokens —
          // protein sequences, paths, hashes — inside the bubble width
          // instead of pushing the layout horizontally.
          "rounded font-mono text-[0.92em] break-all [overflow-wrap:anywhere]",
          className,
        )}
        {...props}
      >
        {children}
      </code>
    );
  },
};

/**
 * Adaptive throttle: shorter texts get responsive updates, longer texts
 * throttle harder to maintain stable frame rates during streaming.
 */
function getThrottleMs(length: number): number {
  if (length < 1000) return 80;
  if (length < 5000) return 150;
  return 300;
}

/**
 * Hook that throttles a rapidly changing string value. During streaming,
 * the returned value updates at most once per the adaptive throttle interval.
 * When streaming stops, the final value is flushed immediately.
 */
function useThrottledValue(value: string, active: boolean): string {
  const [output, setOutput] = useState(value);
  const lastFlushRef = useRef(0);
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const latestRef = useRef(value);
  latestRef.current = value;

  useEffect(() => {
    if (!active) {
      // Streaming stopped — flush final value immediately
      if (timerRef.current) {
        clearTimeout(timerRef.current);
        timerRef.current = null;
      }
      setOutput(value);
      return;
    }

    const now = Date.now();
    const elapsed = now - lastFlushRef.current;

    const throttleMs = getThrottleMs(value.length);
    if (elapsed >= throttleMs) {
      // Enough time passed — flush now
      lastFlushRef.current = now;
      setOutput(value);
    } else if (!timerRef.current) {
      // Schedule a flush for the remaining time
      timerRef.current = setTimeout(() => {
        timerRef.current = null;
        lastFlushRef.current = Date.now();
        setOutput(latestRef.current);
      }, throttleMs - elapsed);
    }
  }, [value, active]);

  useEffect(() => {
    return () => {
      if (timerRef.current) clearTimeout(timerRef.current);
    };
  }, []);

  return output;
}

const MarkdownTextImpl: FC<{ children: string; isStreaming?: boolean }> = ({
  children,
  isStreaming,
}) => {
  const throttled = useThrottledValue(children, !!isStreaming);

  return (
    // `min-w-0` 让它在 flex/grid 链里可以真的收窄；`overflow-wrap: anywhere`
    // 让长路径、哈希、蛋白序列这类不可断的串在列内换行，而不是把列顶宽。
    <div className="markdown-content min-w-0 text-sm leading-[1.7] [overflow-wrap:anywhere]">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={defaultComponents}
      >
        {throttled}
      </ReactMarkdown>
    </div>
  );
};

export const MarkdownText = memo(MarkdownTextImpl);
