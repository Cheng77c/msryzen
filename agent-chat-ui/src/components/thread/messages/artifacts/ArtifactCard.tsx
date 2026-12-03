import { Download } from "lucide-react";
import { motion } from "framer-motion";

import { useT } from "@/i18n";
import { useArtifactSlot } from "./ArtifactViewer";
import {
  artifactKindIcon,
  artifactTypeLabel,
  formatArtifactSize,
} from "./lib/artifact-labels";
import { resolveArtifactUrl } from "./lib/artifact-url";

export type ArtifactDescriptor = {
  artifact_id: string;
  version: number;
  title: string;
  kind: string | null;
  mime: string | null;
  bytes: number;
  sha256: string;
  url: string;
  provenance?: "tool" | "external";
};

export function ArtifactCard({ artifact }: { artifact: ArtifactDescriptor }) {
  const t = useT();
  // 标题、切换菜单与工具按钮都在面板自己的一行头部里，槽不再单独送标题。
  const { openArtifact, slot } = useArtifactSlot(artifact);
  // Which version this card is. Only one card per artifact survives in a reply
  // now (artifact-message-flow), so the number is what tells a reader that the
  // report they are looking at is the fifth edit and not the first.
  const subtitle =
    `${artifactTypeLabel(artifact, t)} · ${formatArtifactSize(artifact.bytes)}` +
    (artifact.version > 1
      ? ` · ${t("artifact.versionBadge", { n: artifact.version })}`
      : "");
  const canOpen = artifact.kind != null;
  const KindIcon = artifactKindIcon(artifact);

  return (
    <>
      <motion.div
        whileHover={{ y: -1 }}
        whileTap={canOpen ? { scale: 0.998 } : undefined}
        transition={{ duration: 0.15 }}
        role={canOpen ? "button" : undefined}
        tabIndex={canOpen ? 0 : undefined}
        aria-label={canOpen ? t("artifact.open", { title: artifact.title }) : undefined}
        onClick={canOpen ? openArtifact : undefined}
        onKeyDown={
          canOpen
            ? (event) => {
                if (event.key === "Enter" || event.key === " ") {
                  event.preventDefault();
                  openArtifact();
                }
              }
            : undefined
        }
        className={`group/artifact flex w-full min-w-0 items-center gap-3 overflow-hidden rounded-xl border border-line bg-card p-3 text-left transition-colors hover:bg-hover ${
          canOpen ? "cursor-pointer" : ""
        }`}
      >
        <span className="flex size-10 shrink-0 items-center justify-center rounded-lg bg-muted text-fg-muted">
          <KindIcon className="size-5" strokeWidth={1.6} aria-hidden />
        </span>
        <div className="min-w-0 flex-1">
          <span className="block truncate text-[15px] font-medium text-foreground">
            {artifact.title}
          </span>
          <span className="mt-0.5 block truncate text-[13px] text-fg-muted">{subtitle}</span>
        </div>
        <a
          href={resolveArtifactUrl(artifact.url)}
          download
          aria-label={t("artifact.downloadNamed", { title: artifact.title })}
          title={t("artifact.download")}
          onClick={(event) => event.stopPropagation()}
          className="inline-flex size-9 shrink-0 items-center justify-center rounded-lg text-fg-muted transition-colors outline-none hover:bg-muted hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring"
        >
          <Download className="size-4" strokeWidth={1.8} aria-hidden />
        </a>
      </motion.div>
      {slot}
    </>
  );
}
