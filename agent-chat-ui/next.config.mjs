import path from "node:path";
import { fileURLToPath } from "node:url";

/** @type {import('next').NextConfig} */
const nextConfig = {
  // Windows desktop bundle (deploy/windows/bundle/build-bundle.sh) runs
  // `node server.js` from a standalone build. Opt-in so `next start` (Docker,
  // dev) is unchanged. The tracing root must contain the project, or Next
  // silently skips .next/standalone; turbopack.root below would otherwise be
  // taken as the tracing root.
  ...(process.env.NEXT_OUTPUT_STANDALONE === "1"
    ? { output: "standalone", outputFileTracingRoot: import.meta.dirname }
    : {}),
  // Resolve the repository root from this configuration's location.
  turbopack: {
    root: path.resolve(path.dirname(fileURLToPath(import.meta.url)), ".."),
  },
  // `eslint .` reads eslint-suppressions.json (G3 ratchet); Next build-time lint ignores bulk suppressions.
  eslint: {
    ignoreDuringBuilds: true,
  },
  experimental: {
    serverActions: {
      bodySizeLimit: "500mb",
    },
    // Pull only the symbols actually used from heavy barrel packages instead
    // of compiling/serving the whole module graph (matters most for the lucide
    // icon set in dev).
    // NOTE: @antv/x6 and @antv/x6-react-shape are deliberately EXCLUDED. They
    // register node/shape types ("react-shape", default nodes/edges) as import
    // side-effects of their package entry. Under Turbopack, optimizePackageImports
    // rewrites named imports to bypass that entry, so the side-effects never run
    // → "Inherited node 'react-shape' does not exist" when registering bu-card-x6.
    optimizePackageImports: ["lucide-react"],
  },
};

export default nextConfig;
