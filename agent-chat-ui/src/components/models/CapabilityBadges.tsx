import { useModelsT } from "@/i18n/models";
import { formatContext, type CapsSummary } from "@/lib/models";

const chip =
  "rounded border px-1.5 py-0.5 text-[10px] leading-none whitespace-nowrap";

/** 能力徽标：true 实线；工具调用未知（null）虚线并写明「未知」（它决定智能体能否使用）；其余未知与 false 不显示。
 *  compact：单行、放不下的徽标被裁掉（切换器里模型名优先）。 */
export function CapabilityBadges({
  caps,
  compact,
}: {
  caps: CapsSummary;
  compact?: boolean;
}) {
  const t = useModelsT();
  const items: [string, boolean | null][] = [
    [t("capTool"), caps.tool_call],
    [t("capVision"), caps.vision],
    [t("capReasoning"), caps.reasoning],
  ];
  return (
    <span
      className={`inline-flex items-center gap-1 ${compact ? "flex-nowrap" : "flex-wrap"}`}
    >
      {items.map(([label, value], i) =>
        value === false || (value === null && i > 0) ? null : (
          <span
            key={label}
            data-cap={value === null ? "unknown" : "yes"}
            title={value === null ? t("capToolUnknownHint") : undefined}
            className={
              value === null
                ? `${chip} border-dashed text-fg-subtle`
                : `${chip} border-line-strong bg-background text-secondary-foreground`
            }
          >
            {value === null ? t("capToolUnknown") : label}
          </span>
        ),
      )}
      {caps.context_window ? (
        <span className={`${chip} border-line-strong text-secondary-foreground`}>
          {formatContext(caps.context_window)}
        </span>
      ) : null}
    </span>
  );
}
