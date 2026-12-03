import { useT } from "@/i18n";
import { DeleteTarget } from "@/lib/params-review-interrupt";
import { formatToolLabel } from "./tool-labels";

/** Body for `action: "delete"` — shows the concrete node being deleted. */
export function DeleteBody({ target }: { target: DeleteTarget }) {
  const t = useT();
  const cascade = target.cascade && (target.descendant_count ?? 0) > 0;
  const count = target.descendant_count ?? 0;
  const countLabel = target.descendant_count_capped ? `≥ ${count}` : `${count}`;

  return (
    <dl className="grid grid-cols-[auto_1fr] gap-x-5 gap-y-1.5 text-[13.5px] text-secondary-foreground">
      {target.tool && (
        <>
          <dt className="text-fg-subtle">{t("tools.column.tool")}</dt>
          <dd>{formatToolLabel(target.tool, t)}</dd>
        </>
      )}
      {target.status && (
        <>
          <dt className="text-fg-subtle">{t("tools.column.status")}</dt>
          <dd>{target.status}</dd>
        </>
      )}
      {cascade && (
        <>
          <dt className="text-fg-subtle">{t("approval.cascade")}</dt>
          <dd className="font-medium text-destructive">
            {t("approval.cascadeCount", { count: countLabel })}
          </dd>
        </>
      )}
    </dl>
  );
}
