import { Scan, ZoomIn, ZoomOut } from "lucide-react";
import { useRef, useState } from "react";

import { useFilesArtifactsT } from "@/i18n/files-artifacts";
import { cn } from "@/lib/utils";

import type { ArtifactDescriptor } from "../ArtifactCard";
import { resolveArtifactUrl } from "../lib/artifact-url";

const STEPS = [0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4];

/**
 * 图片：默认适应窗口；点图片在「适应窗口」与「原始大小」之间切换，右下角可逐级缩放。
 * 缩放后超出面板的部分滚动查看。
 */
export function ImageViewer({ artifact }: { artifact: ArtifactDescriptor }) {
  const t = useFilesArtifactsT();
  // null = 适应窗口；数字 = 相对原始像素的倍数。
  const [zoom, setZoom] = useState<number | null>(null);
  const [natural, setNatural] = useState<{ w: number; h: number } | null>(null);
  const imgRef = useRef<HTMLImageElement>(null);

  const step = (direction: 1 | -1) => {
    // 从「适应窗口」出发时按图片此刻的实际显示比例算下一级，而不是从 100% 起跳。
    const current =
      zoom ??
      (natural && imgRef.current
        ? imgRef.current.clientWidth / natural.w
        : 1);
    const next =
      direction > 0
        ? STEPS.find((s) => s > current + 1e-6)
        : [...STEPS].reverse().find((s) => s < current - 1e-6);
    setZoom(next ?? current);
  };

  const button =
    "inline-flex size-7 items-center justify-center rounded-md text-fg-muted hover:bg-hover hover:text-foreground disabled:opacity-40";

  return (
    <div className="relative h-full bg-surface-2">
      <div
        className={cn(
          "h-full overflow-auto p-4",
          zoom == null && "flex items-center justify-center",
        )}
      >
        <img
          ref={imgRef}
          src={resolveArtifactUrl(artifact.url)}
          alt={artifact.title}
          title={t("fa.image.toggle")}
          onLoad={(event) =>
            setNatural({
              w: event.currentTarget.naturalWidth,
              h: event.currentTarget.naturalHeight,
            })
          }
          onClick={() => setZoom((z) => (z == null ? 1 : null))}
          className={cn(
            "bg-card",
            zoom == null
              ? "max-h-full max-w-full cursor-zoom-in object-contain"
              : "max-w-none cursor-zoom-out",
          )}
          style={
            zoom != null && natural
              ? { width: natural.w * zoom, height: natural.h * zoom }
              : undefined
          }
        />
      </div>
      <div className="absolute right-3 bottom-3 flex items-center gap-0.5 rounded-lg border border-line bg-popover p-0.5 shadow-[var(--shadow-float)]">
        <button
          type="button"
          onClick={() => step(-1)}
          disabled={zoom != null && zoom <= STEPS[0]}
          aria-label={t("fa.image.zoomOut")}
          title={t("fa.image.zoomOut")}
          className={button}
        >
          <ZoomOut className="size-3.5" strokeWidth={1.6} />
        </button>
        <span className="min-w-12 px-1 text-center text-[11px] text-fg-muted tabular-nums">
          {zoom == null ? t("fa.image.fit") : `${Math.round(zoom * 100)}%`}
        </span>
        <button
          type="button"
          onClick={() => step(1)}
          disabled={zoom != null && zoom >= STEPS[STEPS.length - 1]}
          aria-label={t("fa.image.zoomIn")}
          title={t("fa.image.zoomIn")}
          className={button}
        >
          <ZoomIn className="size-3.5" strokeWidth={1.6} />
        </button>
        <button
          type="button"
          onClick={() => setZoom(null)}
          aria-pressed={zoom == null}
          aria-label={t("fa.image.fit")}
          title={t("fa.image.fit")}
          className={cn(button, zoom == null && "text-foreground")}
        >
          <Scan className="size-3.5" strokeWidth={1.6} />
        </button>
        <button
          type="button"
          onClick={() => setZoom(1)}
          aria-pressed={zoom === 1}
          aria-label={t("fa.image.actual")}
          title={t("fa.image.actual")}
          className={cn(
            button,
            "h-7 w-auto px-1.5 text-[11px] tabular-nums",
            zoom === 1 && "text-foreground",
          )}
        >
          1:1
        </button>
      </div>
    </div>
  );
}
