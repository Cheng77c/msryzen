"use client";

import { isTranslationKey, useT } from "@/i18n";
import { useWorkbenchPaletteT } from "@/i18n/workbench-palette";

/** 工具功能族 id（report、rescoring……）换成显示名；词典里没有的原样显示。
 *  `analysis` 的显示名暂住工具栏分片（主词典的 family.* 里没有它）。 */
export function useFamilyLabel(): (family: string) => string {
  const t = useT();
  const wp = useWorkbenchPaletteT();
  return (family) => {
    const key = `family.${family}`;
    if (isTranslationKey(key)) return t(key);
    return family === "analysis" ? wp("wbPal.family.analysis") : family;
  };
}
