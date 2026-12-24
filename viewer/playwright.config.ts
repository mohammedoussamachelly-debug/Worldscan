import { defineConfig } from "@playwright/test";
import { python } from "./tests/python";

// SOFTWARE_GPU=1 uses the slow software renderer of Chromium: for machines without a GPU, as in CI.
const software = process.env.SOFTWARE_GPU === "1";
const args = software
  ? ["--enable-unsafe-webgpu", "--use-webgpu-adapter=swiftshader", "--enable-unsafe-swiftshader"]
  : ["--enable-unsafe-webgpu", "--enable-webgpu-developer-features", "--force_high_performance_gpu"];

// BROWSER_PATH picks a browser, for instance one that Windows is told to run on the faster GPU.
const executablePath = process.env.BROWSER_PATH;

export default defineConfig({
  testDir: "tests",
  globalSetup: "./tests/gpu/setup.ts",
  timeout: 90_000,
  workers: 1, // tests share one GPU
  webServer: [
    {
      // --bypass-lock: the tests also run while `npm run dev` is open.
      command:
        "node node_modules/vite/bin/vite.js --port 5199 --strictPort --host 127.0.0.1 --bypass-lock",
      url: "http://127.0.0.1:5199",
    },
    { command: `"${python()}" tests/site/serve.py 5198`, url: "http://127.0.0.1:5198" },
  ],
  use: {
    baseURL: "http://127.0.0.1:5199",
    channel: executablePath ? undefined : (process.env.BROWSER_CHANNEL ?? "chromium"),
    launchOptions: { args, executablePath },
  },
  projects: [
    { name: "gpu", testMatch: "gpu/*.spec.ts" },
    {
      name: "site", // the real web site, so it needs `npm run build` first
      testMatch: "site/*.spec.ts",
      use: { baseURL: "http://127.0.0.1:5198" },
    },
    { name: "bench", testMatch: "bench/*.spec.ts", timeout: 300_000 },
  ],
});
