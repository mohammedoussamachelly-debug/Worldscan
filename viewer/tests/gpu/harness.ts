/** Gives the Playwright tests access to the GPU code, outside the real page. */
import { type ImageFormat, openDevice, Renderer } from "../../src/gpu/renderer";
import { RadixSorter } from "../../src/gpu/sort";
import { parsePly } from "../../src/ply";
import { type CameraEntry, type View, viewFromEntry } from "../../src/view";

const { device, name } = await openDevice();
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
  const scene = parsePly(await (await fetch(url)).arrayBuffer());
  return { renderer: await Renderer.create(device, scene, "bgra8unorm", format), count: scene.count };
}

/** Largest and average difference with an image made by the Python renderer. */
async function compare(folder: string, index: number, format: ImageFormat) {
  if (format === "rgba32float" && !device.features.has("float32-blendable")) return undefined;
  const cameras: CameraEntry[] = await (await fetch(`${folder}/cameras.json`)).json();
  const reference = new Float32Array(
    await (await fetch(`${folder}/reference_${index}.bin`)).arrayBuffer(),
  );
  const { renderer } = await load(`${folder}/scene.ply`, format);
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

/** Walk along a closed path. GPU times per pass, and the time for whole frames without a screen. */
async function benchmark(url: string, cameras: CameraEntry[], width: number, height: number, frames: number) {
  const { renderer, count } = await load(url);
  const samples: { project: number; sort: number; draw: number }[] = [];
  const views: View[] = cameras.map((entry) => {
    const scale = Math.max(width / entry.width, height / entry.height);
    const focal = entry.fx * scale;
    return { ...viewFromEntry(entry), fx: focal, fy: focal, cx: width / 2, cy: height / 2, width, height };
  });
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

const api = { name, errors, checkSort, compare, benchmark };
export type Harness = typeof api;
declare global {
  interface Window {
    harness: Harness;
  }
}
window.harness = api;
