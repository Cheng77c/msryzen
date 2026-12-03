#!/usr/bin/env node
// Sync JSON Schema param files from the backend single-source-of-truth
// (topdown_agent/schemas/tool-params/) into the frontend bundle at
// src/generated/tool-params/. Runs pre-dev and pre-build; idempotent.
//
// Do NOT edit the source files from the frontend; this script treats the
// backend directory as read-only.

import { readdirSync, mkdirSync, rmSync, copyFileSync, cpSync, existsSync, statSync, readFileSync, realpathSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

// agent-chat-ui/ is the frontend root; go one level up to reach the monorepo
// root and then into topdown_agent/schemas/tool-params.
const FRONTEND_ROOT = resolve(__dirname, "..");
const REPO_ROOT = resolve(FRONTEND_ROOT, "..");
const SRC_DIR = join(REPO_ROOT, "topdown_agent", "schemas", "tool-params");
const DEST_DIR = join(FRONTEND_ROOT, "src", "generated", "tool-params");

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
  for (const name of ["tool-params", "data-kinds.json", "contracts"]) {
    compare(join(REPO_ROOT, "topdown_agent/schemas", name), join(FRONTEND_ROOT, "src/generated", name));
  }
  if (differences.length) {
    console.error(`[sync-tool-schemas] check FAILED:\n${differences.join("\n")}\nRun sync-tool-schemas.mjs explicitly to regenerate.`);
    process.exitCode = 1;
  } else {
    console.log("[sync-tool-schemas] check passed: tool-params, data-kinds.json, contracts are byte-identical; no orphan files");
  }
}

function clearGenerated(dir) {
  if (!existsSync(dir)) return;
  // Only these exact generated directories are owned by this script.
  if (![DEST_DIR, join(FRONTEND_ROOT, "src/generated/contracts")].includes(dir) || realpathSync(dir) !== dir) {
    throw new Error(`Refusing to remove unexpected generated path: ${dir}`);
  }
  rmSync(dir, { recursive: true, force: true });
}

function main() {
  if (!existsSync(SRC_DIR)) {
    console.error(
      `[sync-tool-schemas] Source directory not found: ${SRC_DIR}\n` +
        `Expected backend-owned schemas under topdown_agent/schemas/tool-params/.`,
    );
    process.exit(1);
  }

  const stat = statSync(SRC_DIR);
  if (!stat.isDirectory()) {
    console.error(`[sync-tool-schemas] Not a directory: ${SRC_DIR}`);
    process.exit(1);
  }

  // Clear target to guarantee idempotency (stale files can't linger).
  if (existsSync(DEST_DIR)) {
    clearGenerated(DEST_DIR);
  }
  mkdirSync(DEST_DIR, { recursive: true });

  const entries = readdirSync(SRC_DIR).filter((name) => name.endsWith(".json"));
  if (entries.length === 0) {
    console.error(
      `[sync-tool-schemas] No .json files found in ${SRC_DIR}. Did Phase 0 F-3 land?`,
    );
    process.exit(1);
  }

  entries.sort();
  for (const name of entries) {
    const from = join(SRC_DIR, name);
    const to = join(DEST_DIR, name);
    copyFileSync(from, to);
    console.log(`[sync-tool-schemas] copied ${name}`);
  }

  // The data-kinds table (topdown_agent/data_kinds.py reads the same file).
  const kindsSrc = join(REPO_ROOT, "topdown_agent", "schemas", "data-kinds.json");
  if (!existsSync(kindsSrc)) {
    console.error(`[sync-tool-schemas] Source file not found: ${kindsSrc}`);
    process.exit(1);
  }
  copyFileSync(kindsSrc, join(FRONTEND_ROOT, "src", "generated", "data-kinds.json"));
  console.log("[sync-tool-schemas] copied data-kinds.json");

  // Front/back contract fixtures (schemas + golden responses), the whole tree. The same
  // mechanism as above, so both stacks read the same files (P5-C0, design §7.3).
  const contractsSrc = join(REPO_ROOT, "topdown_agent", "schemas", "contracts");
  if (!existsSync(contractsSrc)) {
    console.error(`[sync-tool-schemas] Source directory not found: ${contractsSrc}`);
    process.exit(1);
  }
  const contractsDest = join(FRONTEND_ROOT, "src", "generated", "contracts");
  clearGenerated(contractsDest);
  cpSync(contractsSrc, contractsDest, { recursive: true });
  console.log("[sync-tool-schemas] copied contracts/");

  console.log(
    `[sync-tool-schemas] synced ${entries.length} schema(s) → src/generated/tool-params/`,
  );
}

if (process.argv.length === 2) main();
else if (process.argv.length === 3 && process.argv[2] === "--check") check();
else { console.error("Usage: sync-tool-schemas.mjs [--check]"); process.exitCode = 2; }
