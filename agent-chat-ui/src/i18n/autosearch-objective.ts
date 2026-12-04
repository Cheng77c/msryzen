export const autosearchObjectiveZh = {
  "as.live.best.proteoforms": "蛋白质形式数",
  "as.live.best.namedPtms": "具名 PTM 蛋白质形式数",
  "as.live.best.namedPtmGain": "具名 PTM 较默认 +{n}",
  "as.live.best.adoptedAnnotation": "留出集具名 PTM +{n}（p={p}），已采纳该配置",
  "as.live.best.adoptedAnnotationNoP": "具名 PTM 解释提升，已采纳该配置",
  "as.live.best.adoptedDepth": "留出集鉴定深度 +{n}（p={p}），已采纳该配置",
  "as.live.best.adoptedDepthNoP": "鉴定深度提升，已采纳该配置",
  "as.objective.badge": "目标：{label}",
  "as.objective.balanced": "综合",
  "as.objective.depth": "深度",
  "as.objective.annotation": "修饰解释",
  "as.out.whyAnnotationUnresolved": "留出集具名 PTM +{g}/−{l}（p={p}），未达显著水平（需 ≤{gate}），保留默认配置。",
} as const;

export type AutosearchObjectiveKey = keyof typeof autosearchObjectiveZh;

export const autosearchObjectiveEn: Record<AutosearchObjectiveKey, string> = {
  "as.live.best.proteoforms": "Proteoforms",
  "as.live.best.namedPtms": "Named-PTM proteoforms",
  "as.live.best.namedPtmGain": "Named PTMs +{n} vs default",
  "as.live.best.adoptedAnnotation": "Named PTMs +{n} on the held-out half (p={p}); configuration adopted",
  "as.live.best.adoptedAnnotationNoP": "Named-PTM annotation improved; configuration adopted",
  "as.live.best.adoptedDepth": "Proteoforms +{n} on the held-out half (p={p}); configuration adopted",
  "as.live.best.adoptedDepthNoP": "Proteoform depth improved; configuration adopted",
  "as.objective.badge": "Objective: {label}",
  "as.objective.balanced": "Balanced",
  "as.objective.depth": "Depth",
  "as.objective.annotation": "PTM annotation",
  "as.out.whyAnnotationUnresolved":
    "Named PTMs +{g}/−{l} on the held-out half (p={p}), not significant (needs ≤ {gate}); default configuration kept.",
};
