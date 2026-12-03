import { useFilesArtifactsT } from "@/i18n/files-artifacts";

/** 产物查看器共用的「加载中」与「加载失败」。 */
export function ViewerLoading() {
  const t = useFilesArtifactsT();
  return <p className="p-6 text-sm text-fg-muted">{t("fa.art.loading")}</p>;
}

export function ViewerError({ error }: { error: string }) {
  const t = useFilesArtifactsT();
  return (
    <p
      role="alert"
      className="p-6 text-sm text-danger"
    >
      {t("fa.art.loadFailed", { error })}
    </p>
  );
}
