import { describe, expect, it } from "vitest";

import { breadcrumbs, displayBreadcrumbs, displayPathLabel, joinPath } from "./file-tree-path";

describe("breadcrumbs", () => {
  it("Windows drive path keeps the drive root and clicks resolve to native paths", () => {
    expect(breadcrumbs("C:\\Users\\x")).toEqual([
      { name: "C:", path: "C:\\" },
      { name: "Users", path: "C:\\Users" },
      { name: "x", path: "C:\\Users\\x" },
    ]);
  });

  it("Chinese directory names on a Windows path", () => {
    const p = "C:\\Users\\14175\\OneDrive\\文档\\Topdown";
    const crumbs = breadcrumbs(p);
    expect(crumbs.map((c) => c.path)).toEqual([
      "C:\\",
      "C:\\Users",
      "C:\\Users\\14175",
      "C:\\Users\\14175\\OneDrive",
      "C:\\Users\\14175\\OneDrive\\文档",
      p,
    ]);
  });

  it("drive root alone", () => {
    expect(breadcrumbs("C:\\")).toEqual([{ name: "C:", path: "C:\\" }]);
  });

  it("UNC path keeps the server and share as the root", () => {
    expect(breadcrumbs("\\\\srv\\share\\a\\b")).toEqual([
      { name: "\\\\srv\\share", path: "\\\\srv\\share\\" },
      { name: "a", path: "\\\\srv\\share\\a" },
      { name: "b", path: "\\\\srv\\share\\a\\b" },
    ]);
  });

  it("POSIX path is unchanged", () => {
    expect(breadcrumbs("/data/x")).toEqual([
      { name: "data", path: "/data" },
      { name: "x", path: "/data/x" },
    ]);
  });

  it("a Windows drive path written with forward slashes stays forward", () => {
    expect(breadcrumbs("C:/Users/x").map((c) => c.path)).toEqual(["C:/", "C:/Users", "C:/Users/x"]);
  });
});

describe("joinPath", () => {
  it("joins with the path's own separator", () => {
    expect(joinPath("C:\\Users\\x", "文档")).toBe("C:\\Users\\x\\文档");
    expect(joinPath("C:\\", "Users")).toBe("C:\\Users");
    expect(joinPath("\\\\srv\\share", "a")).toBe("\\\\srv\\share\\a");
    expect(joinPath("/data", "x")).toBe("/data/x");
    expect(joinPath("/", "data")).toBe("/data");
  });
});

describe("demo workspace path formatting", () => {
  it("hides POSIX and Windows .studio-demo-workspaces/<id> prefixes while preserving click targets", () => {
    const posix = "/w/.studio-demo-workspaces/84ab129f/uploads/a.mzML";
    expect(displayBreadcrumbs(posix, "本次对话的工作区")).toEqual([
      {
        name: "本次对话的工作区",
        path: "/w/.studio-demo-workspaces/84ab129f",
        title: "本次对话的工作区",
      },
      {
        name: "uploads",
        path: "/w/.studio-demo-workspaces/84ab129f/uploads",
        title: "uploads",
      },
      {
        name: "a.mzML",
        path: posix,
        title: "uploads/a.mzML",
      },
    ]);
    expect(displayPathLabel("/w/.studio-demo-workspaces/84ab129f", "本次对话的工作区")).toBe(
      "本次对话的工作区",
    );
    expect(displayPathLabel(posix, "本次对话的工作区")).toBe(
      "本次对话的工作区/uploads/a.mzML",
    );

    const win = "C:\\w\\.studio-demo-workspaces\\84ab129f\\uploads";
    expect(displayBreadcrumbs(win, "This conversation's workspace")).toEqual([
      {
        name: "This conversation's workspace",
        path: "C:\\w\\.studio-demo-workspaces\\84ab129f",
        title: "This conversation's workspace",
      },
      {
        name: "uploads",
        path: win,
        title: "uploads",
      },
    ]);
    expect(displayPathLabel(win, "This conversation's workspace")).toBe(
      "This conversation's workspace/uploads",
    );
  });

  it("leaves non-demo POSIX, Windows drive, and UNC paths byte-identical", () => {
    for (const p of ["/data/x/y", "C:\\Users\\x\\Topdown", "\\\\srv\\share\\a\\b"]) {
      expect(displayBreadcrumbs(p, "本次对话的工作区")).toEqual(
        breadcrumbs(p).map((c) => ({ ...c, title: c.path })),
      );
      expect(displayPathLabel(p, "本次对话的工作区")).toBe(p);
    }
  });
});
