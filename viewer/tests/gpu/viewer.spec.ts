import { expect, type Page, test } from "@playwright/test";
import type {} from "./harness";

const FIXTURE = "/tests/gpu/fixture";

async function openHarness(page: Page): Promise<void> {
  await page.goto("/tests/gpu/harness.html");
  await page.waitForFunction(() => window.harness);
}

test("the GPU sort agrees with a stable CPU sort", async ({ page }) => {
  await openHarness(page);
  console.log("GPU:", await page.evaluate(() => window.harness.name));
  // Around the block size (3840), one key, many equal keys, and a full scene.
  const full = process.env.SOFTWARE_GPU === "1" ? 100_000 : 1_000_000;
  const cases: [number, number][] = [
    [1, 2 ** 24], [255, 2 ** 24], [3839, 2 ** 24], [3840, 2 ** 24], [3841, 2 ** 24],
    [50_000, 3], [full, 2 ** 24],
  ]; // prettier-ignore
  for (const [count, range] of cases) {
    const problem = await page.evaluate(([c, r]) => window.harness.checkSort(c, r), [count, range] as const);
    expect(problem, `${count} keys below ${range}`).toBe("");
  }
  expect(await page.evaluate(() => window.harness.errors)).toEqual([]);
});

// 32-bit blending shows that the equations agree. 16-bit blending, which the viewer uses,
// loses up to about half an 8-bit step (0.002) on average.
// Both renderers skip contributions below 1/255, so rounding can flip a borderline one:
// a pixel may differ by that much, and by twice that where two of them meet.
const LIMITS = {
  rgba32float: { average: 0.0003, largest: 2 / 255 },
  rgba16float: { average: 0.004, largest: 4 / 255 },
};
for (const [format, limit] of Object.entries(LIMITS))
  test(`${format} images match the Python reference renderer`, async ({ page }) => {
    await openHarness(page);
    for (const index of [0, 1, 2]) {
      const result = await page.evaluate(([f, i, g]) => window.harness.compare(f, i, g), [
        FIXTURE, index, format as keyof typeof LIMITS,
      ] as const); // prettier-ignore
      test.skip(!result, "this GPU cannot blend 32-bit floats");
      if (!result) return;
      console.log(`view ${index}: largest ${result.largest.toFixed(4)}, average ${result.average.toFixed(6)}`);
      expect(result.same).toBe(true);
      expect(result.visible).toBeGreaterThan(100);
      expect(result.average).toBeLessThan(limit.average);
      expect(result.largest).toBeLessThan(limit.largest);
    }
    expect(await page.evaluate(() => window.harness.errors)).toEqual([]);
  });

test("a scene can be opened and walked through", async ({ page }) => {
  await page.goto("/");
  const files = ["scene.ply", "cameras.json"].map((name) => `tests/gpu/fixture/${name}`);
  await page.setInputFiles("#files", files);
  await expect(page.locator("#welcome")).toBeHidden({ timeout: 30_000 });
  await expect(page.locator("#stats")).toContainText("1,200 Gaussians");
  const canvas = page.locator("canvas");
  // SwiftShader supports the offscreen GPU checks, but cannot present the WebGPU canvas.
  if (process.env.SOFTWARE_GPU !== "1") {
    const before = await canvas.screenshot();
    await page.keyboard.down("KeyW");
    await page.waitForTimeout(500);
    await page.keyboard.up("KeyW");
    expect((await canvas.screenshot()).equals(before)).toBe(false);
  }
});

test("a wrong file gives a clear message", async ({ page }) => {
  await page.goto("/");
  await page.setInputFiles("#files", { name: "a.ply", mimeType: "", buffer: Buffer.from("hello") });
  await expect(page.locator("#message")).toHaveText("This is not a .ply file.");
});
