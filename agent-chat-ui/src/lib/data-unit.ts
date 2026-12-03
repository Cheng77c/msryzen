// 目录型数据：Bruker 的 `.d` 是一个目录，里面的 analysis.tdf 等文件合起来才是一份数据。
// 界面把这样的目录当作一个数据单元显示与选择，不展开成内部文件，避免用户误选其中一个。

/** 默认按目录名后缀认定的数据目录（大小写不敏感）。 */
export const DATA_UNIT_DIR_EXTS: readonly string[] = [".d"];

/** 目录名是否以给定后缀之一结尾（默认 `.d`）。 */
export function isDataUnitDirName(
  name: string,
  exts: readonly string[] = DATA_UNIT_DIR_EXTS,
): boolean {
  const low = name.toLowerCase();
  return exts.some((e) => low.endsWith(e.toLowerCase()) && low.length > e.length);
}
