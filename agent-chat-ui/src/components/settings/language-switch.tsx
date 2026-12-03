"use client";

import { useLang, type Lang } from "@/i18n";

/** 设置弹窗里的语言下拉。 */
export function LanguageSelect({ inRow = false }: { inRow?: boolean }) {
  const { lang, setLang, t } = useLang();
  return (
    <div className="flex items-center gap-3">
      {!inRow && (
        <span className="text-[13px] font-medium text-foreground">
          {t("lang.label")}
        </span>
      )}
      <select
        data-testid="lang-select"
        aria-label={t("lang.label")}
        className="h-8 rounded-md border border-line-strong bg-background px-2 text-[13px] text-foreground"
        value={lang}
        onChange={(event) => setLang(event.target.value as Lang)}
      >
        <option value="zh">{t("lang.zh")}</option>
        <option value="en">{t("lang.en")}</option>
      </select>
    </div>
  );
}

