import { expect, type Page, test } from "@playwright/test";

const problems: string[] = [];
test.beforeEach(({ page }) => {
  problems.length = 0;
  page.on("pageerror", (error) => problems.push(error.message));
  page.on("console", (m) => m.text().includes("Content Security Policy") && problems.push(m.text()));
});
test.afterEach(() => expect(problems).toEqual([]));

async function upload(page: Page, title: string, body: string): Promise<void> {
  await page.goto("/");
  await page.fill("#title", title);
  await page.setInputFiles("#video", { name: "v.mp4", mimeType: "video/mp4", buffer: Buffer.from(body) });
  await page.click("#form button");
  await expect(page).toHaveURL(/\/s\/[\w-]{22}\/$/);
}

test("a visitor opens a room of the gallery and searches it", async ({ page }) => {
  await page.goto("/");
  await expect(page.locator(".credit a")).toHaveAttribute("href", "https://example.org/");
  await page.click("text=Synthetic room");
  await expect(page.locator("#welcome")).toBeHidden({ timeout: 30_000 });
  await expect(page).toHaveTitle("Synthetic room · WorldScan");
  await expect(page.locator("#credit")).toHaveText("Made by code");
  await page.fill("#query", "piano");
  await page.press("#query", "Enter");
  await expect(page.locator("#found")).toHaveText("No “piano” found here.");
  await page.fill("#query", "blue table");
  await page.press("#query", "Enter");
  await expect(page.locator("#found")).not.toContainText(/No|Searching|not work/);
  await page.click("#home");
  await expect(page.locator("#rooms li")).toHaveCount(1);
});

test("an uploaded room is made, trained elsewhere, shared by link and deleted", async ({ page, browser }) => {
  await upload(page, "My <i>room</i>", "a video");
  await expect(page.locator("#name")).toHaveText("My <i>room</i>");
  await expect(page.locator(".active")).toHaveText("Work out where the camera was");
  await expect(page.locator("#train")).toBeVisible({ timeout: 15_000 });
  const url = page.url();

  const stranger = await (await browser.newContext()).newPage();
  await stranger.goto(url);
  await expect(stranger.locator("#now")).toHaveText("This room is not finished yet.");
  await expect(stranger.locator("#train")).toBeHidden();
  await expect(stranger.locator("#manage")).toBeHidden();

  const download = page.waitForEvent("download");
  await page.click("#bundle");
  expect((await download).suggestedFilename()).toBe("bundle.zip");
  await page.setInputFiles("#result", { name: "a.ply", mimeType: "", buffer: Buffer.from("wrong") });
  await expect(page.locator("#trouble")).toContainText("not a trained scene");
  await page.setInputFiles("#result", "tests/gpu/fixture/result.zip");
  await expect(page.locator("#stats")).toContainText("1,200 Gaussians", { timeout: 30_000 });
  await page.fill("#query", "blue table"); // the index came with the scene
  await page.press("#query", "Enter");
  await expect(page.locator("#found")).not.toHaveText(/^$|No|Searching|not work/);
  await expect(stranger.locator("#stats")).toContainText("1,200 Gaussians", { timeout: 30_000 });

  await page.click("#home");
  await expect(page.locator("#rooms li")).toHaveCount(1); // not in the gallery
  page.on("dialog", (dialog) => dialog.accept());
  await page.click("#own button");
  await expect(page.locator("#mine")).toBeHidden();
  expect((await page.goto(url))?.status()).toBe(404);
  await expect(page.locator("#name")).toHaveText("No room here");
});

test("a video that cannot be used gives the reason", async ({ page }) => {
  await upload(page, "Dark room", "broken");
  await expect(page.locator("#now")).toHaveText("The video is too blurry.", { timeout: 15_000 });
});

test("the pages fit a phone", async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 740 });
  await page.goto("/");
  await expect(page.locator("#rooms li")).toHaveCount(1);
  const overflow = () => page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
  expect(await overflow()).toBeLessThanOrEqual(0);
});
