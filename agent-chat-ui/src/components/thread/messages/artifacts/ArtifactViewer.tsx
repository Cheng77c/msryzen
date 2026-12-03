import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { KeyboardEvent as ReactKeyboardEvent } from "react";
import { ArrowLeft, Check, ChevronDown } from "lucide-react";

import { useArtifact, useArtifactOpen } from "@/components/thread/artifact";
import { useT } from "@/i18n";
import { useFilesArtifactsT } from "@/i18n/files-artifacts";
import { artifactsWithDigest } from "@/lib/thread-digest";
import { cn } from "@/lib/utils";
import { useStreamContext } from "@/providers/Stream";

import type { ArtifactDescriptor } from "./ArtifactCard";
import { ArtifactPanel } from "./ArtifactPanel";
import {
  artifactKindIcon,
  artifactTypeLabel,
  formatArtifactSize,
} from "./lib/artifact-labels";

/**
 * 面板头部左侧：图标 + 标题；本线程有多个产物时标题本身就是切换菜单的开关。
 * 菜单开着时焦点在菜单里：方向键 / Home / End 移动，Esc 关闭并把焦点还给标题，
 * 焦点离开（Tab、点别处、点进报告 iframe）即关闭。
 */
export function ArtifactHeading({
  current,
  artifacts,
  onSelect,
  onBack,
}: {
  current: ArtifactDescriptor;
  artifacts: ArtifactDescriptor[];
  onSelect: (artifact: ArtifactDescriptor) => void;
  /** 回到产物卡片列表。面板占满整个标签页，没有它只有一个产物时就退不回去。 */
  onBack?: () => void;
}) {
  const t = useT();
  const fa = useFilesArtifactsT();
  const KindIcon = artifactKindIcon(current);
  const [menuOpen, setMenuOpen] = useState(false);
  const wrapRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);
  const switchable = artifacts.length > 1;
  const meta = `${artifactTypeLabel(current, t)} · ${formatArtifactSize(current.bytes)}`;

  const items = () =>
    Array.from(
      menuRef.current?.querySelectorAll<HTMLButtonElement>(
        "[role=menuitemradio]:not(:disabled)",
      ) ?? [],
    );

  // 打开时把焦点放到当前项（没有就第一项），键盘用户不必再按一次 Tab。
  useEffect(() => {
    if (!menuOpen) return;
    const list = items();
    (list.find((el) => el.getAttribute("aria-checked") === "true") ?? list[0])
      ?.focus();
  }, [menuOpen]);

  const close = useCallback((restoreFocus: boolean) => {
    setMenuOpen(false);
    if (restoreFocus) triggerRef.current?.focus();
  }, []);

  function onMenuKeyDown(event: ReactKeyboardEvent<HTMLDivElement>) {
    const list = items();
    const index = list.indexOf(document.activeElement as HTMLButtonElement);
    const move = (next: number) => {
      event.preventDefault();
      list[(next + list.length) % list.length]?.focus();
    };
    if (event.key === "ArrowDown") move(index + 1);
    else if (event.key === "ArrowUp") move(index - 1);
    else if (event.key === "Home") move(0);
    else if (event.key === "End") move(list.length - 1);
    else if (event.key === "Escape") {
      // 不让 Esc 冒到 window：全屏查看也听 Esc，关菜单不该顺带退出全屏。
      event.preventDefault();
      event.stopPropagation();
      close(true);
    }
  }

  const title = (
    <span className="truncate text-sm font-medium text-foreground">
      {current.title}
    </span>
  );

  return (
    <div
      ref={wrapRef}
      className="relative flex min-w-0 items-center gap-2"
      onBlur={(event) => {
        if (!wrapRef.current?.contains(event.relatedTarget as Node | null)) {
          setMenuOpen(false);
        }
      }}
    >
      {onBack && (
        <button
          type="button"
          data-testid="artifact-back"
          onClick={onBack}
          aria-label={fa("fa.art.back")}
          title={fa("fa.art.back")}
          className="-ml-1 inline-flex size-7 shrink-0 items-center justify-center rounded-md text-fg-muted hover:bg-hover hover:text-foreground"
        >
          <ArrowLeft className="size-4" strokeWidth={1.6} />
        </button>
      )}
      <span className="flex size-7 shrink-0 items-center justify-center rounded-md border border-line bg-surface-2">
        <KindIcon
          className="size-3.5 text-fg-muted"
          strokeWidth={1.6}
          aria-hidden
        />
      </span>
      {switchable ? (
        <button
          ref={triggerRef}
          type="button"
          data-testid="artifact-switcher"
          aria-haspopup="menu"
          aria-expanded={menuOpen}
          aria-label={t("artifacts.switch", { title: current.title })}
          title={`${current.title}\n${meta}`}
          onClick={() => setMenuOpen((v) => !v)}
          onKeyDown={(event) => {
            if (event.key === "ArrowDown" && !menuOpen) {
              event.preventDefault();
              setMenuOpen(true);
            }
          }}
          className="-ml-1 flex min-w-0 items-center gap-1 rounded-md px-1 py-1 text-left hover:bg-hover"
        >
          {title}
          <ChevronDown
            className={cn(
              "size-3.5 shrink-0 text-fg-muted transition-transform",
              menuOpen && "rotate-180",
            )}
          />
        </button>
      ) : (
        <span
          className="flex min-w-0"
          title={`${current.title}\n${meta}`}
        >
          {title}
        </span>
      )}
      <span className="hidden shrink-0 text-xs text-fg-subtle @4xl:inline">
        {meta}
      </span>

      {switchable && menuOpen && (
        <div
          ref={menuRef}
          role="menu"
          aria-label={t("artifacts.list")}
          onKeyDown={onMenuKeyDown}
          className="absolute top-full left-0 z-30 mt-1 flex max-h-[60vh] w-[min(24rem,calc(100vw-2rem))] flex-col overflow-y-auto rounded-lg border border-line bg-popover p-1 text-popover-foreground shadow-[var(--shadow-float)]"
        >
          {artifacts.map((artifact) => {
            const checked = artifact.artifact_id === current.artifact_id;
            return (
              <button
                key={artifact.artifact_id}
                type="button"
                role="menuitemradio"
                aria-checked={checked}
                disabled={artifact.kind == null}
                onClick={() => {
                  if (!checked) onSelect(artifact);
                  close(true);
                }}
                className={cn(
                  "flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left outline-none hover:bg-hover focus-visible:bg-hover disabled:cursor-default disabled:opacity-60",
                  checked && "bg-selected",
                )}
              >
                <Check
                  className={cn(
                    "size-3.5 shrink-0 text-foreground",
                    !checked && "invisible",
                  )}
                />
                <span className="min-w-0 flex-1 truncate text-[13px] text-foreground">
                  {artifact.title}
                </span>
                <span className="shrink-0 text-[11px] text-fg-muted">
                  {artifactTypeLabel(artifact, t)} ·{" "}
                  {formatArtifactSize(artifact.bytes)}
                </span>
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}

/**
 * 门户槽里的内容。切换产物不换槽：同一个槽改显示另一个产物，门户槽的全局互斥
 * 因此原样成立，聊天流里点开的卡片也带同一个切换菜单。
 */
function ArtifactViewer({
  artifact,
  shownId,
  onShow,
}: {
  artifact: ArtifactDescriptor;
  shownId: string | null;
  onShow: (artifactId: string) => void;
}) {
  const stream = useStreamContext();
  const [, closeArtifact] = useArtifactOpen();
  const digest = stream.threadDigest ?? null;
  const artifacts = useMemo(
    () => artifactsWithDigest(digest, stream.messages),
    [digest, stream.messages],
  );
  const shown =
    (shownId != null &&
      artifacts.find((item) => item.artifact_id === shownId)) ||
    artifact;

  return (
    <ArtifactPanel
      artifact={shown}
      heading={
        <ArtifactHeading
          current={shown}
          artifacts={artifacts}
          onSelect={(next) => onShow(next.artifact_id)}
          onBack={closeArtifact}
        />
      }
    />
  );
}

/**
 * 占一个产物门户槽。返回打开函数与要渲染的槽元素：重新点开卡片时回到卡片自己的
 * 产物，而不是停在上次从菜单切过去的那个。
 */
export function useArtifactSlot(artifact: ArtifactDescriptor) {
  const [Slot, { setOpen }] = useArtifact();
  const [shownId, setShownId] = useState<string | null>(null);
  const openArtifact = useCallback(() => {
    setShownId(null);
    setOpen(true);
  }, [setOpen]);

  const slot = (
    <Slot>
      <ArtifactViewer
        artifact={artifact}
        shownId={shownId}
        onShow={setShownId}
      />
    </Slot>
  );
  return { openArtifact, slot };
}
