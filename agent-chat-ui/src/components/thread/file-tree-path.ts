// Path helpers for the file picker. The backend reports native paths, so the
// picker must follow Windows (`C:\Users\x`, `\\server\share\x`) as well as
// POSIX (`/data/x`) conventions.

export interface Crumb {
  name: string;
  path: string;
  title?: string;
}

const DRIVE = /^[A-Za-z]:(?=[\\/]|$)/;
const UNC = /^\\\\[^\\]+\\+[^\\]+/;
const DEMO_WORKSPACE_DIR = ".studio-demo-workspaces";

/** Separator used by a native path: backslash for Windows drive/UNC paths. */
function sepOf(p: string): string {
  return p.includes("\\") || (DRIVE.test(p) && !p.includes("/")) ? "\\" : "/";
}

export function joinPath(base: string, name: string): string {
  const sep = sepOf(base);
  const trimmed = base.replace(/[\\/]+$/, "");
  // A bare drive ("C:") or empty POSIX root still needs its separator.
  return `${trimmed}${sep}${name}`;
}

/** Ancestor segments, each with the absolute path that a click should open. */
export function breadcrumbs(current: string): Crumb[] {
  const crumbs: Crumb[] = [];
  const sep = sepOf(current);
  let rest = current;
  let acc: string;
  const unc = UNC.exec(current);
  const drive = DRIVE.exec(current);
  if (unc) {
    const root = unc[0];
    crumbs.push({ name: root, path: root + "\\" });
    acc = root;
    rest = current.slice(unc[0].length);
  } else if (drive) {
    crumbs.push({ name: drive[0], path: drive[0] + sep });
    acc = drive[0];
    rest = current.slice(drive[0].length);
  } else {
    acc = "";
  }
  for (const p of rest.split(/[\\/]+/).filter(Boolean)) {
    acc += sep + p;
    crumbs.push({ name: p, path: acc });
  }
  return crumbs;
}

/**
 * Identify whether a path sits inside a per-session demo workspace
 * (`.studio-demo-workspaces/<id>`) and split off relative segments.
 */
export function demoWorkspaceInfo(current: string): {
  rootPath: string;
  relativeSegments: string[];
} | null {
  const all = breadcrumbs(current);
  const markerIdx = all.findIndex((c) => c.name === DEMO_WORKSPACE_DIR);
  if (markerIdx < 0 || markerIdx + 1 >= all.length) return null;
  return {
    rootPath: all[markerIdx + 1].path,
    relativeSegments: all.slice(markerIdx + 2).map((c) => c.name),
  };
}

/** Breadcrumbs that replace internal demo workspace prefixes with a readable label. */
export function displayBreadcrumbs(
  current: string,
  sessionWorkspaceLabel: string,
): Crumb[] {
  const info = demoWorkspaceInfo(current);
  if (!info) {
    return breadcrumbs(current).map((c) => ({ ...c, title: c.path }));
  }
  const all = breadcrumbs(current);
  const rootIdx = all.findIndex((c) => c.path === info.rootPath);
  const relCrumbs = all.slice(rootIdx + 1).map((c, idx) => ({
    name: c.name,
    path: c.path,
    title: info.relativeSegments.slice(0, idx + 1).join("/"),
  }));
  return [
    { name: sessionWorkspaceLabel, path: info.rootPath, title: sessionWorkspaceLabel },
    ...relCrumbs,
  ];
}

/** Footer display path that hides internal demo workspace prefixes. */
export function displayPathLabel(
  path: string,
  sessionWorkspaceLabel: string,
): string {
  const info = demoWorkspaceInfo(path);
  if (!info) return path;
  if (info.relativeSegments.length === 0) return sessionWorkspaceLabel;
  return `${sessionWorkspaceLabel}/${info.relativeSegments.join("/")}`;
}
