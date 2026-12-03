import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterAll, beforeAll, describe, expect, it } from "vitest";

import { DemoPresets } from "./DemoPresets";

const repo = process.env.DEMO_E2E_REPO;
const scratch = process.env.DEMO_E2E_SCRATCH;
const prompt = "Read the synthetic sample.\r\nReport its contents.\n";
let server: ChildProcessWithoutNullStreams;
let base: string;

describe.skipIf(!repo || !scratch)("demo journey", () => {
  beforeAll(async () => {
    const source = join(scratch!, "source");
    const state = join(scratch!, "state");
    const promptFile = join(scratch!, "prompt.txt");
    const configFile = join(scratch!, "presets.json");
    await mkdir(source, { recursive: true });
    await mkdir(state, { recursive: true });
    await writeFile(join(source, "sample.txt"), "synthetic data\n");
    await writeFile(promptFile, prompt);
    await writeFile(configFile, JSON.stringify({
      workspace_root: join(scratch!, "copies"),
      presets: [{ id: "small", title: { zh: "合成演示", en: "Synthetic demo" },
        description: { zh: "一份小型数据", en: "A small dataset" }, duration_minutes: 1,
        prompt_file: promptFile, workspace: source }],
    }));
    const env: NodeJS.ProcessEnv = { ...process.env, PYTHONPATH: repo!, STUDIO_WORKSPACE: state,
      STUDIO_DEMO_PRESETS: configFile, PYTHONDONTWRITEBYTECODE: "1", TOPDOWN_TOOL_DETECT: "0" };
    delete env.STUDIO_DB_PATH;
    server = spawn("python", ["-u", "-m", "tests.e2e.demo_test_server"], { env });
    const line = await new Promise<string>((resolve, reject) => {
      let output = "";
      const timer = setTimeout(() => reject(new Error("test server startup timed out")), 30000);
      server.stdout.on("data", (chunk: Buffer) => {
        output += chunk.toString();
        if (output.includes("\n")) {
          clearTimeout(timer);
          resolve(output.split("\n")[0]);
        }
      });
      server.once("error", reject);
      server.once("exit", (code) => reject(new Error(`test server exited: ${code}`)));
    });
    base = `http://127.0.0.1:${JSON.parse(line).port}`;
    window.history.replaceState({}, "", `/?apiUrl=${encodeURIComponent(base)}`);
  }, 40000);

  afterAll(async () => {
    window.history.replaceState({}, "", "/");
    if (server && server.exitCode === null) {
      const exited = new Promise<void>((resolve) => server.once("exit", () => resolve()));
      server.stdin.end("stop\n");
      await exited;
    }
  }, 30000);

  it("opens a new session with a copy and the exact preset message", async () => {
    render(<DemoPresets onStarted={(id) => {
      const url = new URL(window.location.href);
      url.searchParams.set("threadId", id);
      window.history.replaceState({}, "", url);
    }} />);
    expect(await screen.findByText("合成演示")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "开始" }));
    await waitFor(() => expect(new URLSearchParams(window.location.search).get("threadId")).toBeTruthy(),
      { timeout: 12000 });
    const threadId = new URLSearchParams(window.location.search).get("threadId");
    const response = await fetch(`${base}/test-state/${threadId}`);
    const state = await response.json();
    expect(state.metadata.title).toBe("合成演示");
    expect(state.messages[0].type).toBe("human");
    expect(state.messages[0].content).toEqual([{ type: "text", text: prompt }]);
    expect(await readFile(join(state.workspace, "sample.txt"), "utf8")).toBe("synthetic data\n");
    await writeFile(join(state.workspace, "sample.txt"), "changed\n");
    expect(await readFile(join(scratch!, "source", "sample.txt"), "utf8")).toBe("synthetic data\n");
  }, 20000);
});
