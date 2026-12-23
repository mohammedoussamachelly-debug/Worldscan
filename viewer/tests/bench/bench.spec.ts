/**
 * Measures the GPU time of each part of a frame along the camera path of a scene.
 *
 *   SCENE_PLY=scene.ply CAMERAS=cameras.json npm run bench
 *
 * With REPORT=file.json, the result is also saved, for benchmarks/make_tables.py. SCENE_NAME
 * names the scene in it.
 *
 * Times come from the GPU's own clock, so the refresh rate of the screen does not limit them.
 */
import { createReadStream, readFileSync, statSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { expect, test } from "@playwright/test";
import type {} from "../gpu/harness";

const [WIDTH, HEIGHT, FRAMES] = [1920, 1080, 300];

test("benchmark", async ({ page, browser }) => {
  const { SCENE_PLY: ply, CAMERAS: cameraFile } = process.env;
  test.skip(!ply || !cameraFile, "set SCENE_PLY and CAMERAS");
  const server = createServer((_, response) => {
    response.setHeader("Access-Control-Allow-Origin", "*");
    createReadStream(ply!).pipe(response);
  }).listen(0, "127.0.0.1");
  await new Promise((resolve) => server.once("listening", resolve));
  const url = `http://127.0.0.1:${(server.address() as AddressInfo).port}/scene.ply`;

  await page.goto("/tests/gpu/harness.html");
  await page.waitForFunction(() => window.harness);
  const cameras = JSON.parse(readFileSync(cameraFile!, "utf-8"));
  const { count, visible, samples } = await page.evaluate(
    ([u, c, w, h, f]) => window.harness.benchmark(u, c, w, h, f),
    [url, cameras, WIDTH, HEIGHT, FRAMES] as const,
  );
  server.close();
  expect(await page.evaluate(() => window.harness.errors)).toEqual([]);

  const at = (values: number[], share: number) =>
    Number(values.sort((a, b) => a - b)[Math.floor((values.length - 1) * share)]!.toFixed(2));
  const parts = ["project", "sort", "draw"] as const;
  const totals = samples.map((s) => s.project + s.sort + s.draw);
  const report = {
    scene: process.env.SCENE_NAME ?? "unnamed",
    measured_at: new Date().toISOString(),
    gpu: await page.evaluate(() => window.harness.name),
    browser: `${browser.browserType().name()} ${browser.version()}`,
    resolution: [WIDTH, HEIGHT],
    gaussians: count,
    most_visible: visible,
    ply_megabytes: Number((statSync(ply!).size / 1e6).toFixed(1)),
    frames: samples.length,
    median_ms: Object.fromEntries(parts.map((p) => [p, at(samples.map((s) => s[p]), 0.5)])),
    total_ms: { median: at(totals, 0.5), p95: at(totals, 0.95) },
  };
  if (process.env.REPORT)
    writeFileSync(process.env.REPORT, `${JSON.stringify(report, null, 2)}\n`);
  console.log(`===== VIEWER BENCHMARK =====\n${JSON.stringify(report, null, 2)}`);
});
