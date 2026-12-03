import { ChevronRight } from "lucide-react";
import { useState } from "react";

import { useFilesArtifactsT } from "@/i18n/files-artifacts";
import { cn } from "@/lib/utils";

/** 默认展开到第几层：再深就先收起，免得一份大 JSON 一打开就铺满几千行。 */
const OPEN_DEPTH = 2;
/** 一个对象 / 数组先显示多少个子项，其余点「显示其余」再出。 */
const CHILD_LIMIT = 200;

/** 能按 JSON 解析就返回解析结果，否则 `undefined`。 */
export function tryParseJson(text: string): { value: unknown } | undefined {
  try {
    return { value: JSON.parse(text) };
  } catch {
    return undefined;
  }
}

function Primitive({ value }: { value: unknown }) {
  if (typeof value === "string") {
    return <span className="break-all text-foreground">&quot;{value}&quot;</span>;
  }
  if (typeof value === "number") {
    return <span className="text-foreground tabular-nums">{String(value)}</span>;
  }
  // null / 布尔：弱化颜色，与字符串、数字区分开。
  return <span className="text-fg-muted italic">{String(value)}</span>;
}

function JsonNode({
  name,
  value,
  depth,
}: {
  name: string | null;
  value: unknown;
  depth: number;
}) {
  const t = useFilesArtifactsT();
  const container = value !== null && typeof value === "object";
  const [open, setOpen] = useState(depth < OPEN_DEPTH);
  const [all, setAll] = useState(false);

  const label =
    name == null ? null : (
      <span className="text-fg-muted">
        {name}
        <span className="text-fg-subtle">: </span>
      </span>
    );

  if (!container) {
    return (
      <div
        className="py-px"
        style={{ paddingLeft: `${depth * 1}rem` }}
      >
        <span className="inline-block w-4" />
        {label}
        <Primitive value={value} />
      </div>
    );
  }

  const isArray = Array.isArray(value);
  const entries = isArray
    ? (value as unknown[]).map((v, i) => [String(i), v] as const)
    : Object.entries(value as Record<string, unknown>);
  const [openBrace, closeBrace] = isArray ? ["[", "]"] : ["{", "}"];
  const summary = isArray
    ? t("fa.json.items", { n: entries.length })
    : t("fa.json.keys", { n: entries.length });
  const visible = all ? entries : entries.slice(0, CHILD_LIMIT);

  return (
    <div>
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center rounded-sm py-px text-left hover:bg-hover"
        style={{ paddingLeft: `${depth * 1}rem` }}
      >
        <ChevronRight
          className={cn(
            "size-3.5 w-4 shrink-0 text-fg-subtle transition-transform",
            open && "rotate-90",
          )}
          strokeWidth={1.6}
          aria-hidden
        />
        {label}
        <span className="text-fg-subtle">
          {openBrace}
          {!open && (
            <>
              <span className="mx-1 font-sans text-[11px]">{summary}</span>
              {closeBrace}
            </>
          )}
        </span>
      </button>
      {open && (
        <>
          {visible.map(([key, child]) => (
            <JsonNode
              key={key}
              name={isArray ? null : key}
              value={child}
              depth={depth + 1}
            />
          ))}
          {visible.length < entries.length && (
            <button
              type="button"
              onClick={() => setAll(true)}
              className="py-0.5 font-sans text-[11px] text-fg-muted underline-offset-2 hover:text-foreground hover:underline"
              style={{ paddingLeft: `${(depth + 1) * 1}rem` }}
            >
              {t("fa.json.showAll", { n: entries.length - visible.length })}
            </button>
          )}
          <div
            className="py-px text-fg-subtle"
            style={{ paddingLeft: `${depth * 1 + 1}rem` }}
          >
            {closeBrace}
          </div>
        </>
      )}
    </div>
  );
}

/** 可折叠的 JSON 树：默认展开两层，对象 / 数组可逐层展开收起。 */
export function JsonTree({ value }: { value: unknown }) {
  return (
    <div
      data-testid="json-tree"
      className="p-3 font-mono text-[12px] leading-[1.6]"
    >
      <JsonNode
        name={null}
        value={value}
        depth={0}
      />
    </div>
  );
}
