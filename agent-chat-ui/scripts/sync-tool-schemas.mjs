#!/usr/bin/env node
// Sync backend-owned shared schema artifacts (data-kinds.json and contracts/)
// into agent-chat-ui/src/generated/. Tool parameter schemas are served live
// from /api/tools/{name} and are no longer synced here.
// Runs pre-dev and pre-build; idempotent.

import {
  readdirSync,
  mkdirSync,
  rmSync,
  copyFileSync,
  cpSync,
  existsSync,
  statSync,
  readFileSync,
  realpathSync,
} from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

const FRONTEND_ROOT = resolve(__dirname, "..");
const REPO_ROOT = resolve(FRONTEND_ROOT, "..");
const GENERATED_ROOT = join(FRONTEND_ROOT, "src", "generated");
const LEGACY_TOOL_PARAMS_DIR = join(GENERATED_ROOT, "tool-params");
const CONTRACTS_DEST = join(GENERATED_ROOT, "contracts");

// --check is read-only: never call main() or repair a stale/missing copy.
function check() {
  const differences = [];
  function compare(source, dest) {
    if (!existsSync(dest)) { differences.push(`missing ${dest}`); return; }
    if (statSync(source).isDirectory()) {
      if (!statSync(dest).isDirectory()) { differences.push(`not a directory ${dest}`); return; }
      const names = readdirSync(source).sort();
      for (const name of names) compare(join(source, name), join(dest, name));
      for (const name of readdirSync(dest).sort()) {
        if (!names.includes(name)) differences.push(`orphan ${join(dest, name)}`);
      }
    } else if (!statSync(dest).isFile() || !readFileSync(source).equals(readFileSync(dest))) {
      differences.push(`changed ${dest}`);
    }
  }
  if (existsSync(LEGACY_TOOL_PARAMS_DIR)) {
    differences.push(`stale ${LEGACY_TOOL_PARAMS_DIR} (tool-params load from /api/tools)`);
  }
  for (const name of ["data-kinds.json", "contracts"]) {
    compare(join(REPO_ROOT, "topdown_agent/schemas", name), join(GENERATED_ROOT, name));
  }
  if (differences.length) {
    console.error(`[sync-tool-schemas] check FAILED:\n${differences.join("\n")}\nRun sync-tool-schemas.mjs explicitly to regenerate.`);
    process.exitCode = 1;
  } else {
    console.log("[sync-tool-schemas] check passed: data-kinds.json, contracts are byte-identical; no orphan files");
  }
}

function clearGenerated(dir) {
  if (!existsSync(dir)) return;
  // Only these exact generated directories are owned by this script.
  if (![LEGACY_TOOL_PARAMS_DIR, CONTRACTS_DEST].includes(dir) || realpathSync(dir) !== dir) {
    throw new Error(`Refusing to remove unexpected generated path: ${dir}`);
  }
  rmSync(dir, { recursive: true, force: true });
}

function main() {
  mkdirSync(GENERATED_ROOT, { recursive: true });
  // Clean up any leftover generated tool-params directory from older builds.
  if (existsSync(LEGACY_TOOL_PARAMS_DIR)) {
    clearGenerated(LEGACY_TOOL_PARAMS_DIR);
  }

  // The data-kinds table (topdown_agent/data_kinds.py reads the same file).
  const kindsSrc = join(REPO_ROOT, "topdown_agent", "schemas", "data-kinds.json");
  if (!existsSync(kindsSrc)) {
    console.error(`[sync-tool-schemas] Source file not found: ${kindsSrc}`);
    process.exit(1);
  }
  copyFileSync(kindsSrc, join(GENERATED_ROOT, "data-kinds.json"));
  console.log("[sync-tool-schemas] copied data-kinds.json");

  // Front/back contract fixtures (schemas + golden responses), the whole tree.
  const contractsSrc = join(REPO_ROOT, "topdown_agent", "schemas", "contracts");
  if (!existsSync(contractsSrc)) {
    console.error(`[sync-tool-schemas] Source directory not found: ${contractsSrc}`);
    process.exit(1);
  }
  clearGenerated(CONTRACTS_DEST);
  cpSync(contractsSrc, CONTRACTS_DEST, { recursive: true });
  console.log("[sync-tool-schemas] copied contracts/");
}

if (process.argv.length === 2) main();
else if (process.argv.length === 3 && process.argv[2] === "--check") check();
else { console.error("Usage: sync-tool-schemas.mjs [--check]"); process.exitCode = 2; }
