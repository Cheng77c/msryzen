import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";
import path from "node:path";

// Vitest config for unit tests on the dual-panel slice.
// - jsdom environment for React Testing Library hook/component tests
// - alias `@/` → ./src to match tsconfig paths
// - excludes Playwright E2E (`tests/`) and the legacy node:test
//   `*.test.mts` file under src/components/thread/messages.
export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "./src"),
    },
  },
  test: {
    globalSetup: ["./vitest.global-setup.ts"],
    environment: "jsdom",
    globals: true,
    setupFiles: ["./vitest.setup.ts"],
    include: ["src/**/*.{test,spec}.{ts,tsx}"],
    exclude: [
      "node_modules/**",
      "tests/**",
      "src/components/thread/messages/**/*.test.mts",
    ],
  },
});
