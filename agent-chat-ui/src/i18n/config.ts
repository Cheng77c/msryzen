export type Lang = "zh" | "en";

export function isLang(value: unknown): value is Lang {
  return value === "zh" || value === "en";
}

/** 构建可指定默认语言；未指定或取值不合法时保留中文。 */
const configuredDefaultLang = process.env.NEXT_PUBLIC_DEFAULT_LANG;
export const DEFAULT_LANG: Lang = isLang(configuredDefaultLang)
  ? configuredDefaultLang
  : "zh";
