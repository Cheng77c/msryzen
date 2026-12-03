/**
 * 桌面外壳（Electron）经 preload 暴露的 `window.desktop`。浏览器直接访问时没有这个对象，
 * 所有「只在桌面版出现」的界面（自绘标题栏、控件不可选中等）都以它为准。
 */
export interface ShellSettings {
  keepInBackground: boolean;
  startAtLogin: boolean;
}

export interface DesktopShell {
  isShell: true;
  platform: string;
  /** 自绘标题栏高度（px），与主进程的 titleBarOverlay 高度一致 */
  titlebarHeight: number;
  /** Windows 11 Mica 材质生效：标题栏背景要透明 */
  mica: boolean;
  /** 点击「分析结束」系统通知后，外壳要求定位到某个对话；返回取消订阅函数 */
  /** 外壳设置（托盘常驻、开机后台启动）；旧版外壳没有这两个方法 */
  getShellSettings?: () => Promise<ShellSettings>;
  setShellSettings?: (patch: Partial<ShellSettings>) => Promise<ShellSettings>;
  /** 托盘菜单「新建对话」；返回取消订阅函数 */
  onNewThread?: (cb: () => void) => () => void;
  onOpenThread?: (cb: (threadId: string) => void) => () => void;
  /** 外壳的运行时状态（含各服务的就绪情况）；旧版外壳没有 services 字段 */
  runtimeStatus?: () => Promise<{ services?: ShellServiceState[] }>;
  /** 服务就绪状态变化；返回取消订阅函数。旧版外壳没有这个方法 */
  onServicesChanged?: (cb: (services: ShellServiceState[]) => void) => () => void;
  /**
   * 系统通知（窗口在前台时外壳不发；同 tag 的替换旧的）；点击后外壳经 onOpenThread 定位到 threadId。
   * 返回是否发出。旧版外壳没有这个方法，那时由外壳主进程自己发「分析结束」通知。
   */
  notify?: (n: { title: string; body: string; threadId?: string; tag?: string }) => Promise<boolean>;
  /** 上报需要处理的对话数，用于托盘与任务栏角标；首次上报后系统通知改由界面发。旧版外壳没有这个方法 */
  setBadge?: (c: ShellBadgeCounts) => Promise<boolean>;
  /** 启动打点：只接受固定节点名，主进程写进启动记录；旧版外壳没有这个方法 */
  markStartup?: (node: string, item?: string, detail?: string) => Promise<unknown>;
  /** 外壳观察到有分析开始或结束：界面应立即刷新运行状态；返回取消订阅函数。旧版外壳没有这个方法 */
  onActivityChanged?: (cb: () => void) => () => void;
}

/** 角标计数（按对话，三类互斥）：待批准、出错且未读、有新结果 */
export interface ShellBadgeCounts {
  attention: number;
  error: number;
  unread: number;
}

export interface ShellServiceState {
  name: "agent" | "viewer" | "chatui";
  state: "pending" | "waiting" | "ok" | "failed";
}

export function getDesktopShell(): DesktopShell | null {
  if (typeof window === "undefined") return null;
  const d = (window as unknown as { desktop?: Partial<DesktopShell> }).desktop;
  return d && d.isShell === true ? (d as DesktopShell) : null;
}
