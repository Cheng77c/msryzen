// Generation is explicit. Never repair drift before a test can detect it.
import { execFileSync } from "node:child_process";

export default function setup() {
  execFileSync("node", ["scripts/sync-tool-schemas.mjs", "--check"], { stdio: "inherit" });
}
