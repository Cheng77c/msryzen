"use client";

/**
 * 表格类组件：只读表格与产物文件清单。
 *
 * 排序做在组件里而不是要 agent 排好：agent 给的是数据，顺序是用户的事。排序
 * 只认「全是数字」与「其余按字符串」两档——猜日期格式猜错一次，用户看到的就是
 * 一份顺序莫名其妙的表。
 */
import { useMemo, useState } from "react";
import { ArrowDown, ArrowUp, FileText } from "lucide-react";

import { useM10bT } from "@/i18n/m10b";
import { cn } from "@/lib/utils";

import type { FileListProps, TableProps } from "../catalog";
import { formatValue } from "./primitives";

/** 行数上限的兜底：agent 传了 `max_rows` 就听它的，否则 200 行。 */
const DEFAULT_MAX_ROWS = 200;

type Cell = string | number;

function compare(a: Cell, b: Cell): number {
  if (typeof a === "number" && typeof b === "number") return a - b;
  return String(a).localeCompare(String(b));
}

export function TableBlock({ columns, rows, caption, max_rows }: TableProps) {
  const t = useM10bT();
  const [sort, setSort] = useState<{ col: number; asc: boolean } | null>(null);
  const limit = max_rows && max_rows > 0 ? max_rows : DEFAULT_MAX_ROWS;

  const ordered = useMemo(() => {
    if (!sort) return rows;
    const copy = [...rows];
    copy.sort((ra, rb) => {
      const delta = compare(ra[sort.col] ?? "", rb[sort.col] ?? "");
      return sort.asc ? delta : -delta;
    });
    return copy;
  }, [rows, sort]);

  const shown = ordered.slice(0, limit);

  if (rows.length === 0) {
    return (
      <p
        data-testid="block-table"
        className="text-muted-foreground rounded-lg border px-3 py-2 text-xs"
      >
        {t("block.emptyTable")}
      </p>
    );
  }

  return (
    <div
      data-testid="block-table"
      className="overflow-hidden rounded-[14px] border"
    >
      <div className="max-h-80 overflow-auto">
        <table className="w-full text-xs">
          {caption ? (
            <caption className="text-muted-foreground px-3 py-2 text-left text-[11px]">
              {caption}
            </caption>
          ) : null}
          <thead className="bg-surface-2 sticky top-0">
            <tr>
              {columns.map((col, idx) => {
                const active = sort?.col === idx;
                return (
                  <th
                    key={`${col}-${idx}`}
                    scope="col"
                    // aria-sort 归列头本身（columnheader），不归里面那个按钮。
                    aria-sort={
                      active ? (sort.asc ? "ascending" : "descending") : "none"
                    }
                    className="px-2 py-1.5 text-left font-medium"
                  >
                    <button
                      type="button"
                      onClick={() =>
                        setSort((prev) =>
                          prev?.col === idx
                            ? { col: idx, asc: !prev.asc }
                            : { col: idx, asc: true },
                        )
                      }
                      className="hover:text-foreground inline-flex items-center gap-1"
                    >
                      {col}
                      {/* 排序方向给箭头，不靠加粗或颜色单独表达。 */}
                      {active ? (
                        sort.asc ? (
                          <ArrowUp className="size-3" />
                        ) : (
                          <ArrowDown className="size-3" />
                        )
                      ) : null}
                    </button>
                  </th>
                );
              })}
            </tr>
          </thead>
          <tbody className="divide-border divide-y">
            {shown.map((row, r) => (
              <tr key={r}>
                {columns.map((_, c) => (
                  <td
                    key={c}
                    className="px-2 py-1 tabular-nums"
                  >
                    {formatValue(row[c] ?? "")}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {ordered.length > shown.length ? (
        <p className="text-muted-foreground border-t px-3 py-1.5 text-[11px]">
          {t("block.truncated")}
        </p>
      ) : null}
    </div>
  );
}

/** 1024 进制，保留一位小数。只给量级感，不做精确换算。 */
function humanBytes(bytes: number): string {
  const units = ["B", "KB", "MB", "GB", "TB"];
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return `${unit === 0 ? value : value.toFixed(1)} ${units[unit]}`;
}

/**
 * 设计稿给 `file_list` 写的是「点击进文件标签页预览」。**这一版只读**：ui_block
 * 渲染在聊天流里，那里拿不到坞的句柄（产物卡片是靠 `artifact.tsx` 的上下文绕
 * 过去的，而那个文件不在本轨道范围内）。为一个尚无后端生产者的通道先铺一条
 * 跨层的线不值当，缺口写在报告里。
 */
export function FileListBlock({ files }: FileListProps) {
  return (
    <ul
      data-testid="block-file-list"
      className="divide-border divide-y rounded-md border"
    >
      {files.map((file, idx) => (
        <li
          key={`${file.path}-${idx}`}
          className="flex items-center gap-2 px-3 py-1.5"
        >
          <FileText
            className="text-muted-foreground size-3.5 shrink-0"
            aria-hidden
          />
          <span
            className="text-foreground min-w-0 flex-1 truncate text-xs"
            title={file.path}
          >
            {file.path}
          </span>
          {file.type ? (
            <span className="text-muted-foreground shrink-0 text-[11px]">
              {file.type}
            </span>
          ) : null}
          {typeof file.bytes === "number" ? (
            <span className="text-muted-foreground shrink-0 text-[11px] tabular-nums">
              {humanBytes(file.bytes)}
            </span>
          ) : null}
        </li>
      ))}
    </ul>
  );
}
