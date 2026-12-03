import {
  ArrowLeftRight,
  AudioWaveform,
  ChartColumn,
  ChartScatter,
  Database,
  FileText,
  Hexagon,
  Layers,
  Library,
  ListOrdered,
  ScanSearch,
  Search,
  ShieldCheck,
  Tag,
  Wrench,
  type LucideIcon,
} from "lucide-react";

/** 功能族 id → 工具条目左侧的小图标。只表示「这类工具做什么」，不带颜色；
 *  不认识的族（工作区工具包自带的标签）用扳手。 */
const ICONS: Record<string, LucideIcon> = {
  "search-engine": Search,
  rescoring: ListOrdered,
  validation: ShieldCheck,
  quant: ChartColumn,
  dia: Layers,
  library: Library,
  database: Database,
  deconvolution: AudioWaveform,
  feature: ScanSearch,
  convert: ArrowLeftRight,
  ptm: Tag,
  glyco: Hexagon,
  report: FileText,
  analysis: ChartScatter,
};

export function familyIcon(family: string): LucideIcon {
  return ICONS[family] ?? Wrench;
}
