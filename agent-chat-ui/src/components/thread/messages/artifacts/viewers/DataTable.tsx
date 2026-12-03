import { ArrowDown, ArrowUp, ArrowUpDown, Search } from "lucide-react";
import { useDeferredValue, useMemo, useState } from "react";

import { useFilesArtifactsT } from "@/i18n/files-artifacts";
import { cn } from "@/lib/utils";

/** 数字解析：空串与缺值保持缺值（NaN），不当成 0。 */
export function num(value: string | null | undefined): number {
  if (value == null || value === "") return Number.NaN;
  return Number(value);
}

const COUNT = new Intl.NumberFormat("en-US");
export const formatCount = (n: number) => COUNT.format(n);

/** 一次多显示的行数。几万行的表一次全渲染会卡住整个界面，所以分批显示。 */
const PAGE = 500;

type Sort = { column: number; ascending: boolean };

/**
 * 只读数据表：粘性表头、整列为数字的列右对齐并用等宽数字、单元格不折行（长文本
 * 截断，悬停看全文）、点表头排序、按任意单元格筛选、分批显示。
 *
 * 「文件」页签的预览与产物的表格查看器共用这一份。
 */
export function DataTable({
  headers,
  rows,
  testId,
  partial = false,
}: {
  headers: string[];
  rows: string[][];
  testId?: string;
  /** 只读到了文件开头：行数不是全表行数，计数要这么写。 */
  partial?: boolean;
}) {
  const t = useFilesArtifactsT();
  const [sort, setSort] = useState<Sort | null>(null);
  const [query, setQuery] = useState("");
  const deferredQuery = useDeferredValue(query.trim().toLowerCase());
  const [limit, setLimit] = useState(PAGE);

  const numeric = useMemo(
    () =>
      headers.map((_, column) => {
        let seen = false;
        for (const row of rows) {
          const value = row[column] ?? "";
          if (value === "") continue;
          if (!Number.isFinite(num(value))) return false;
          seen = true;
        }
        return seen;
      }),
    [headers, rows],
  );

  const filtered = useMemo(() => {
    if (!deferredQuery) return rows;
    return rows.filter((row) =>
      row.some((cell) => cell.toLowerCase().includes(deferredQuery)),
    );
  }, [rows, deferredQuery]);

  const sorted = useMemo(() => {
    if (sort == null) return filtered;
    const isNumeric = numeric[sort.column];
    return [...filtered].sort((left, right) => {
      const a = left[sort.column] ?? "";
      const b = right[sort.column] ?? "";
      // 缺值永远排在最后，无论升降序。
      if (a === "" || b === "") return a === b ? 0 : a === "" ? 1 : -1;
      const comparison = isNumeric
        ? num(a) - num(b)
        : a.localeCompare(b, undefined, { numeric: true });
      return sort.ascending ? comparison : -comparison;
    });
  }, [filtered, sort, numeric]);

  const shown = sorted.slice(0, limit);
  const remaining = sorted.length - shown.length;

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="flex shrink-0 items-center gap-2 border-b border-line px-3 py-1.5">
        <label className="flex h-7 min-w-0 flex-1 items-center gap-1.5 rounded-md border border-line bg-background px-2 text-xs text-fg-muted focus-within:border-line-strong sm:max-w-64">
          <Search className="size-3.5 shrink-0" strokeWidth={1.6} aria-hidden />
          <input
            type="search"
            value={query}
            onChange={(event) => {
              setQuery(event.target.value);
              setLimit(PAGE);
            }}
            placeholder={t("fa.table.filter")}
            aria-label={t("fa.table.filter")}
            className="min-w-0 flex-1 bg-transparent text-foreground outline-none placeholder:text-fg-subtle"
          />
        </label>
        <span className="ml-auto shrink-0 text-[11px] text-fg-subtle tabular-nums">
          {deferredQuery
            ? t("fa.table.matched", {
                m: formatCount(sorted.length),
                n: formatCount(rows.length),
              })
            : t(partial ? "fa.table.rowsRead" : "fa.table.rows", {
                n: formatCount(rows.length),
              })}
        </span>
      </div>

      <div className="min-h-0 flex-1 overflow-auto">
        <table
          data-testid={testId}
          className="min-w-full border-separate border-spacing-0 text-[12px]"
        >
          <thead>
            <tr>
              {headers.map((header, column) => {
                const active = sort?.column === column;
                const Icon = !active
                  ? ArrowUpDown
                  : sort.ascending
                    ? ArrowUp
                    : ArrowDown;
                return (
                  <th
                    key={column}
                    scope="col"
                    aria-sort={
                      active
                        ? sort.ascending
                          ? "ascending"
                          : "descending"
                        : undefined
                    }
                    className={cn(
                      "sticky top-0 z-10 border-b border-line bg-surface-2 p-0 font-medium whitespace-nowrap text-fg-muted",
                      numeric[column] ? "text-right" : "text-left",
                    )}
                  >
                    <button
                      type="button"
                      aria-label={t("fa.table.sortBy", { name: header })}
                      title={header}
                      onClick={() =>
                        setSort((current) => ({
                          column,
                          ascending:
                            current?.column === column
                              ? !current.ascending
                              : true,
                        }))
                      }
                      className={cn(
                        "group/sort inline-flex w-full items-center gap-1 px-2.5 py-1.5 hover:text-foreground",
                        numeric[column] && "flex-row-reverse",
                        active && "text-foreground",
                      )}
                    >
                      <span className="max-w-[18rem] truncate">{header}</span>
                      <Icon
                        className={cn(
                          "size-3 shrink-0",
                          !active &&
                            "opacity-0 group-hover/sort:opacity-60 group-focus-visible/sort:opacity-60",
                        )}
                        strokeWidth={1.6}
                        aria-hidden
                      />
                    </button>
                  </th>
                );
              })}
            </tr>
          </thead>
          <tbody>
            {shown.map((row, rowIndex) => (
              <tr
                key={rowIndex}
                className="hover:bg-hover/60"
              >
                {headers.map((_, column) => {
                  const value = row[column] ?? "";
                  return (
                    <td
                      key={column}
                      title={value.length > 40 ? value : undefined}
                      className={cn(
                        "border-b border-line/70 px-2.5 py-1 text-foreground",
                        numeric[column] && "text-right font-mono tabular-nums",
                      )}
                    >
                      {/* 表格单元格不认 max-width，截断要靠里面这一层。 */}
                      <div className="max-w-[24rem] truncate">{value}</div>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
        {sorted.length === 0 && rows.length > 0 && (
          // 表格横向滚动过时，提示仍要停在可见区域的左边。
          <p className="sticky left-0 px-3 py-4 text-xs text-fg-subtle">
            {t("fa.table.noMatch")}
          </p>
        )}
        {remaining > 0 && (
          <div className="sticky left-0 flex w-max items-center gap-3 px-3 py-3 text-[11px] text-fg-subtle">
            <span className="tabular-nums">
              {t("fa.table.shown", { shown: formatCount(shown.length) })}
            </span>
            <button
              type="button"
              onClick={() => setLimit((n) => n + PAGE)}
              className="rounded-md border border-line-strong px-2.5 py-1 text-xs text-foreground hover:bg-hover"
            >
              {t("fa.table.more", { n: formatCount(Math.min(PAGE, remaining)) })}
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
