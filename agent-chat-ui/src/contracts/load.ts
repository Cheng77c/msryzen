// Reads the front/back contract fixtures (P5-C0). The files are the backend's own
// (topdown_agent/schemas/contracts/), copied here by scripts/sync-tool-schemas.mjs.
import { createHash } from "node:crypto";
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative, resolve, sep } from "node:path";
import Ajv2020 from "ajv/dist/2020.js";

export const GENERATED = resolve(__dirname, "../generated/contracts");
export const BACKEND = resolve(__dirname, "../../../topdown_agent/schemas/contracts");

export type Fixture = {
  id: string;
  interface: string;
  legacy: boolean;
  schema: string;
  status: number;
  request?: { method: string; path: string; query?: Record<string, string>; body?: unknown };
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  response: any;
};

function walk(dir: string): string[] {
  return readdirSync(dir).flatMap((n) => {
    const p = join(dir, n);
    return statSync(p).isDirectory() ? walk(p) : [p];
  });
}

export function fixtures(): Fixture[] {
  const root = join(GENERATED, "fixtures");
  return walk(root)
    .filter((p) => p.endsWith(".json"))
    .sort()
    .map((p) => {
      const j = JSON.parse(readFileSync(p, "utf8"));
      const rel = relative(root, p).split(sep).join("/");
      return { ...j, id: rel.replace(/\.json$/, ""), legacy: rel.includes("/legacy/") };
    });
}

export const only = (iface: string, legacy = false) =>
  fixtures().filter((f) => f.interface === iface && f.legacy === legacy);

const ajv = new Ajv2020({ allErrors: true, strict: false });
export function validate(schemaFile: string, data: unknown): string[] {
  let fn = ajv.getSchema(`https://topdown-agent.local/schemas/contracts/${schemaFile}`);
  if (!fn) {
    ajv.addSchema(JSON.parse(readFileSync(join(GENERATED, schemaFile), "utf8")));
    fn = ajv.getSchema(`https://topdown-agent.local/schemas/contracts/${schemaFile}`)!;
  }
  return fn(data) ? [] : (fn.errors ?? []).map((e) => `${e.instancePath} ${e.message}`);
}

/** Same algorithm as tests/api/test_contracts.py::dir_hash. */
export function dirHash(root: string): string {
  const h = createHash("sha256");
  for (const p of walk(root).sort((a, b) => (relative(root, a) < relative(root, b) ? -1 : 1))) {
    h.update(Buffer.concat([
      Buffer.from(relative(root, p).split(sep).join("/")), Buffer.from([0]), readFileSync(p), Buffer.from([0]),
    ]));
  }
  return h.digest("hex");
}

/** A fetch stub answering every request with this fixture's status and body. */
export function answer(f: Fixture) {
  return async () =>
    new Response(JSON.stringify(f.response), { status: f.status, headers: { "content-type": "application/json" } });
}
