import type { ReactNode } from "react";

/** 面板空状态：圆形图标底 + 标题 + 一句说明 + 可选操作。各停靠栏标签页共用，保证留白与字号一致。 */
export function EmptyState({
  icon,
  title,
  hint,
  action,
}: {
  icon: ReactNode;
  title: string;
  hint?: string;
  action?: ReactNode;
}) {
  return (
    <div className="mx-auto flex h-full max-w-xs flex-col items-center justify-center gap-3 px-4 pb-[8vh] text-center">
      <span className="flex size-11 items-center justify-center rounded-full bg-muted text-fg-muted">
        {icon}
      </span>
      <h3 className="text-[15px] font-medium text-foreground">{title}</h3>
      {hint && <p className="text-[13px] leading-relaxed text-pretty text-fg-muted">{hint}</p>}
      {action && <div className="mt-1">{action}</div>}
    </div>
  );
}
