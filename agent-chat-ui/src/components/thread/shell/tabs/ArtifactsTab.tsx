"use client";

import { FileText } from "lucide-react";
import { useMemo } from "react";

import { EmptyState } from "@/components/ui/empty-state";
import { useT } from "@/i18n";
import { artifactsWithDigest } from "@/lib/thread-digest";
import { useStreamContext } from "@/providers/Stream";

import { ArtifactContent, useArtifactOpen } from "../../artifact";
import { ArtifactCard } from "../../messages/artifacts/ArtifactCard";
import type { DockTabProps } from "../dock-types";

/**
 * 产物标签页：打开了产物时，门户槽占满整个面板（标题、切换菜单与工具按钮在面板
 * 自己的一行头部里）；没打开时整个面板是本线程的产物卡片列表。
 *
 * 卡片列表在打开产物后只是隐藏而不卸载：每张卡片都是自己那个门户槽的持有者，
 * 卸载了槽里的内容也就没了。`artifact.tsx` 本身一行不改。
 */
export function ArtifactsTab(_props: DockTabProps) {
  const t = useT();
  const stream = useStreamContext();
  const [anyOpen] = useArtifactOpen();
  const digest = stream.threadDigest ?? null;
  const artifacts = useMemo(
    () => artifactsWithDigest(digest, stream.messages),
    [digest, stream.messages],
  );

  return (
    <div className="flex h-full min-h-0 w-full flex-col bg-card">
      <div
        hidden={!anyOpen}
        className="flex min-h-0 flex-1 flex-col"
      >
        <ArtifactContent className="relative min-h-0 flex-1 bg-card" />
      </div>
      <div
        hidden={anyOpen}
        data-testid="artifact-list"
        aria-label={t("artifacts.list")}
        className="min-h-0 flex-1 overflow-y-auto bg-card"
      >
        {artifacts.length === 0 ? (
          <EmptyState
            icon={<FileText className="size-5" strokeWidth={1.6} />}
            title={t("artifacts.emptyTitle")}
            hint={t("artifacts.empty")}
          />
        ) : (
          <div className="flex flex-col gap-3 p-4">
            <p className="text-xs text-fg-subtle">
              {t("artifacts.pickOne")}
            </p>
            {artifacts.map((artifact) => (
              <ArtifactCard
                key={artifact.artifact_id}
                artifact={artifact}
              />
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
