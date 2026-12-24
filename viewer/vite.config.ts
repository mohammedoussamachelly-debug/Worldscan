import { defineConfig } from "vitest/config";

export default defineConfig({
  // The viewer, and the other pages of the web site.
  build: { rollupOptions: { input: ["index.html", "site.html"] } },
  worker: { format: "es" },
  test: { include: ["tests/unit/**/*.test.ts"] },
});
