import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import type { SkillEntry } from "@/lib/skill-mentions";

// The list that opens above the chat box while the user types `/name`.
export function SkillPickerMenu({
  skills,
  highlight,
  onPick,
  onHighlight,
}: {
  skills: SkillEntry[];
  highlight: number;
  onPick: (name: string) => void;
  onHighlight: (index: number) => void;
}) {
  const t = useT();
  return (
    <div
      role="listbox"
      aria-label={t("skill.listAria")}
      className="absolute bottom-full left-0 z-20 mb-2 w-full max-w-[520px] overflow-hidden rounded-xl border border-line-strong bg-white shadow-lg"
    >
      <div className="border-b border-line px-3 py-1.5 text-[11px] text-fg-subtle">
        {t("skill.pickerHint")}
      </div>
      <ul className="max-h-64 overflow-y-auto py-1">
        {skills.map((s, i) => (
          <li
            key={s.name}
            role="option"
            aria-selected={i === highlight}
            onMouseDown={(e) => {
              e.preventDefault(); // keep focus in the textarea
              onPick(s.name);
            }}
            onMouseEnter={() => onHighlight(i)}
            className={cn(
              "cursor-pointer px-3 py-1.5",
              i === highlight && "bg-background",
            )}
          >
            <div className="flex items-center gap-2">
              <span className="font-mono text-[13px] text-brand">/{s.name}</span>
              {s.scope === "workspace" && (
                <span className="rounded bg-muted px-1.5 text-[10px] text-fg-muted">
                  {t("skill.workspaceScope")}
                </span>
              )}
            </div>
            <div className="line-clamp-1 text-[12px] text-fg-muted">{s.description}</div>
          </li>
        ))}
      </ul>
    </div>
  );
}
