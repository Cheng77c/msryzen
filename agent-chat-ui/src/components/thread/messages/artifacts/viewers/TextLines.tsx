import { useMemo, useState } from "react";

import { useFilesArtifactsT } from "@/i18n/files-artifacts";
import { cn } from "@/lib/utils";

import { formatCount } from "./DataTable";

/** 一次渲染的行数上限；日志动辄几万行，一次全出会卡住界面。 */
const PAGE = 2000;

/**
 * 等宽纯文本：可选行号、可选自动换行。不换行时长行横向滚动，日志的列对齐不被打乱。
 */
export function TextLines({
  text,
  lineNumbers,
  wrap,
}: {
  text: string;
  lineNumbers: boolean;
  wrap: boolean;
}) {
  const t = useFilesArtifactsT();
  const lines = useMemo(() => text.split(/\r?\n/), [text]);
  const [limit, setLimit] = useState(PAGE);
  const shown = lines.length > limit ? lines.slice(0, limit) : lines;
  const remaining = lines.length - shown.length;
  const gutter = `${String(lines.length).length + 1}ch`;

  return (
    <div
      data-testid="text-lines"
      className="p-3 font-mono text-[11.5px] leading-[1.6] text-foreground"
    >
      <div className={cn(!wrap && "w-max min-w-full")}>
        {shown.map((line, index) => (
          <div
            key={index}
            className="flex"
          >
            {lineNumbers && (
              <span
                aria-hidden
                className="shrink-0 pr-3 text-right text-fg-subtle tabular-nums select-none"
                style={{ width: gutter }}
              >
                {index + 1}
              </span>
            )}
            <span
              className={cn(
                "min-w-0",
                wrap ? "break-all whitespace-pre-wrap" : "whitespace-pre",
              )}
            >
              {line || " "}
            </span>
          </div>
        ))}
      </div>
      {remaining > 0 && (
        <button
          type="button"
          onClick={() => setLimit((n) => n + PAGE)}
          className="mt-3 rounded-md border border-line-strong px-2.5 py-1 font-sans text-xs text-foreground hover:bg-hover"
        >
          {t("fa.text.more", { n: formatCount(Math.min(PAGE, remaining)) })}
        </button>
      )}
    </div>
  );
}
