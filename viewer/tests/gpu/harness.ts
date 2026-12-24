/** Gives the Playwright tests access to the GPU code, outside the real page. */
import { type ImageFormat, openDevice, Renderer } from "../../src/gpu/renderer";
import { RadixSorter } from "../../src/gpu/sort";
import { colourWords, parsePly, SPLAT_FLOATS } from "../../src/ply";
import { type CameraEntry, lens, type View, viewFromEntry } from "../../src/view";
import { readWsplat } from "../../src/wsplat";

const { device, name } = await openDevice();
const FRONT: CameraEntry = { width: 64, height: 48, fx: 50, fy: 50, cx: 32, cy: 24,
  world_to_camera: [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 3], [0, 0, 0, 1]] }; // prettier-ignore
const errors: string[] = [];
device.onuncapturederror = (event) => errors.push(event.error.message);

/** Sort on the GPU and compare every key and value with a stable sort on the CPU. */
async function checkSort(count: number, keyRange: number): Promise<string> {
  const keys = Uint32Array.from({ length: count }, () => Math.floor(Math.random() * keyRange));
  const sorter = await RadixSorter.create(device, count, [0, 8, 16]);
  device.queue.writeBuffer(sorter.input.keys, 0, keys);
  device.queue.writeBuffer(sorter.input.values, 0, Uint32Array.from(keys, (_, i) => i));
  const usage = GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ;
  const read = device.createBuffer({ size: count * 8, usage });
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  sorter.encode(pass);
  pass.end();
  encoder.copyBufferToBuffer(sorter.output.keys, 0, read, 0, count * 4);
  encoder.copyBufferToBuffer(sorter.output.values, 0, read, count * 4, count * 4);
  device.queue.submit([encoder.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const result = new Uint32Array(read.getMappedRange());
  const expected = Uint32Array.from(keys, (_, i) => i).sort((a, b) => keys[a]! - keys[b]! || a - b);
  let problem = "";
  for (let i = 0; i < count && !problem; i++)
    if (result[i] !== keys[expected[i]!] || result[count + i] !== expected[i])
      problem = `position ${i} of ${count}`;
  read.destroy();
  sorter.destroy();
  return problem;
}

async function load(url: string, format?: ImageFormat): Promise<{ renderer: Renderer; count: number }> {
  const file = await fetch(url);
  if (url.endsWith(".wsplat")) {
    let renderer: Renderer | undefined;
    let first = 0;
    for await (const { scene, ready } of readWsplat(file.body!)) {
      renderer ??= await Renderer.create(device, scene, "bgra8unorm", format);
      const words = colourWords(scene.coefficients);
      const splats = scene.splats.slice(first * SPLAT_FLOATS, ready * SPLAT_FLOATS);
      renderer.append({ first, splats, colours: scene.colours.slice(first * words, ready * words) });
      renderer.render(viewFromEntry(FRONT)); // a frame between two layers must do no harm
      first = ready;
    }
    return { renderer: renderer!, count: first };
  }
  const scene = parsePly(await file.arrayBuffer());
  const renderer = await Renderer.create(device, scene, "bgra8unorm", format);
  renderer.append({ first: 0, ...scene });
  return { renderer, count: scene.count };
}

/** Largest and average difference with an image made by the Python renderer. */
async function compare(folder: string, index: number, format: ImageFormat, name = "scene.ply") {
  if (format === "rgba32float" && !device.features.has("float32-blendable")) return undefined;
  const cameras: CameraEntry[] = await (await fetch(`${folder}/cameras.json`)).json();
  const reference = new Float32Array(
    await (await fetch(`${folder}/${name === "scene.ply" ? "reference" : "compact"}_${index}.bin`)).arrayBuffer(),
  );
  const { renderer } = await load(`${folder}/${name}`, format);
  renderer.render(viewFromEntry(cameras[index]!));
  const { pixels: image, visible } = await renderer.readImage();
  renderer.destroy();
  let [largest, total] = [0, 0];
  for (let i = 0; i < image.length; i++) {
    const difference = Math.abs(image[i]! - reference[i]!);
    largest = Math.max(largest, difference);
    total += difference;
  }
  return { largest, average: total / image.length, visible, same: image.length === reference.length };
}

/** Average colour of an image where half of the Gaussians are highlighted, or all, or none. */
async function highlight(folder: string) {
  const cameras: CameraEntry[] = await (await fetch(`${folder}/cameras.json`)).json();
  const { renderer, count } = await load(`${folder}/scene.ply`);
  const words = Math.ceil(count / 32);
  const image = async (bits?: number) => {
    renderer.highlight(bits === undefined ? undefined : new Uint32Array(words).fill(bits));
    renderer.render(viewFromEntry(cameras[0]!));
    const { pixels } = await renderer.readImage();
    const mean = [0, 0, 0];
    pixels.forEach((v, i) => i % 4 < 3 && (mean[i % 4]! += (v * 4) / pixels.length));
    return mean;
  };
  const result = { plain: await image(), none: await image(0), half: await image(0x55555555),
    all: await image(0xffffffff), again: await image() }; // prettier-ignore
  renderer.destroy();
  return result;
}

/** Walk along a closed path. GPU times per pass, and the time for whole frames without a screen. */
async function benchmark(url: string, cameras: CameraEntry[], width: number, height: number, frames: number) {
  const { renderer, count } = await load(url);
  const samples: { project: number; sort: number; draw: number }[] = [];
  // The path of the video, seen through the lens of the viewer.
  const views: View[] = cameras.map((c) => ({ ...viewFromEntry(c), ...lens(width, height) }));
  let visible = 0;
  // An idle laptop GPU runs at a low clock speed: keep it busy until it has sped up.
  const warm = performance.now() + 3000;
  while (performance.now() < warm) {
    renderer.render(views[0]!);
    await device.queue.onSubmittedWorkDone();
  }
  for (let i = 0; i < frames; i++) {
    renderer.times = undefined;
    renderer.render(views[Math.floor((i * views.length) / frames)]!);
    await device.queue.onSubmittedWorkDone();
    while (!renderer.times) await new Promise((resolve) => setTimeout(resolve));
    samples.push(renderer.times);
    if (i % 50 === 0) visible = Math.max(visible, (await renderer.readImage()).visible);
  }
  renderer.destroy();
  return { count, visible, samples };
}

const api = { name, errors, checkSort, compare, highlight, benchmark };
export type Harness = typeof api;
declare global {
  interface Window {
    harness: Harness;
  }
}
window.harness = api;
