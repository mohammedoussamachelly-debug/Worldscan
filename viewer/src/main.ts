import { Controls } from "./controls";
import { openDevice, Renderer } from "./gpu/renderer";
import type { LoaderReply, LoaderRequest } from "./loader.worker";
import { SceneError, type SceneInfo, type ScenePart } from "./ply";
import { type Answer, search, type ServedScene, servedScene } from "./search";
import { type CameraEntry, flight, viewFromEntry, Walker } from "./view";

const find = <T extends Element>(selector: string) => document.querySelector<T>(selector)!;
const canvas = find<HTMLCanvasElement>("canvas");
const welcome = find<HTMLElement>("#welcome");
const message = find<HTMLElement>("#message");
const stats = find<HTMLElement>("#stats");
const walker = new Walker();
const controls = new Controls(canvas, walker);
let current: { renderer: Renderer; label: string } | undefined;
let dirty = true;
let cameras: CameraEntry[] = [];
let flying: { path: ReturnType<typeof flight>; start: number } | undefined;
const FLIGHT_MS = 1400;

function say(text: string): void {
  message.textContent = text;
  welcome.hidden = false;
}

/** Read a scene in the background. `onPart` is called for each part, one at a time. */
function read(
  request: LoaderRequest,
  onPart: (info: SceneInfo, part: ScenePart) => Promise<void> | void,
): Promise<void> {
  const worker = new Worker(new URL("./loader.worker.ts", import.meta.url), { type: "module" });
  let queue: Promise<void> = Promise.resolve();
  return new Promise<void>((resolve, reject) => {
    worker.onmessage = ({ data }: MessageEvent<LoaderReply>) => {
      if ("error" in data) return reject(new SceneError(data.error));
      queue = queue.then(() => onPart(data.info, data.part));
      queue.catch(reject);
      if (data.done) queue.then(resolve, reject);
    };
    worker.onerror = () => reject(new SceneError("The file could not be read."));
    worker.postMessage(request);
  }).finally(() => worker.terminate());
}

async function readCameras(file: File): Promise<CameraEntry[]> {
  const entries: unknown = JSON.parse(await file.text());
  const valid = (c: CameraEntry) =>
    c?.world_to_camera?.length === 4 && c.world_to_camera.flat().every(Number.isFinite);
  if (!Array.isArray(entries) || !entries.length || !entries.every(valid))
    throw new SceneError(`${file.name} is not a cameras.json made by WorldScan.`);
  return entries;
}

const ready = openDevice();
let loading = false;

interface Source {
  name: string;
  from: Blob | string;
}

async function open(scene?: Source, camerasFile?: File, canSearch = false): Promise<void> {
  if (loading || (!scene && !camerasFile)) return;
  loading = true;
  try {
    const { device, name } = await ready;
    const entries = camerasFile && (await readCameras(camerasFile));
    if (entries) cameras = entries;
    if (scene) {
      say(`Opening ${scene.name}…`);
      const compact = /\.wsplat$/i.test(scene.name);
      let renderer: Renderer | undefined;
      await read({ source: scene.from, compact }, async (info, part) => {
        if (!renderer) {
          current?.renderer.destroy(); // first, so that both never need memory at once
          current = undefined;
          const format = navigator.gpu.getPreferredCanvasFormat();
          renderer = await Renderer.create(device, info, format);
          current = { renderer, label: `${info.count.toLocaleString("en")} Gaussians · ${name}` };
          controls.speed = info.radius * 0.4;
          Object.assign(walker, new Walker());
          find<HTMLElement>("#search").hidden = !canSearch;
          show(undefined);
          if (entries) walker.startFrom(entries);
          enter();
        }
        renderer.append(part);
        dirty = true;
      });
    } else if (entries) walker.startFrom(entries);
    dirty = true;
    if (!current) return say("Now add the scene file (.ply or .wsplat).");
    welcome.hidden = true;
  } catch (error) {
    say(error instanceof Error ? error.message : String(error));
  } finally {
    loading = false;
  }
}

function openFiles(files: File[]): void {
  const scene = files.find((f) => /\.(ply|wsplat)$/i.test(f.name));
  void open(scene && { name: scene.name, from: scene }, files.find((f) => /\.json$/i.test(f.name)));
}

/** Leave the welcome screen. */
function enter(): void {
  welcome.hidden = true;
  find<HTMLElement>("footer").hidden = false;
  canvas.focus();
}

let answer: Answer | undefined;
let shown = 0;
let asking = new AbortController();
const query = find<HTMLInputElement>("#query");
const found = find<HTMLOutputElement>("#found");
const next = find<HTMLButtonElement>("#next");

/** Highlight an answer and fly to its first match, or go back to the normal colours. */
function show(result: Answer | undefined): void {
  answer = result;
  current?.renderer.highlight(result?.matches.length ? result.highlight : undefined);
  found.value = result && !result.matches.length ? `No “${result.query}” found here.` : "";
  next.hidden = (result?.matches.length ?? 0) < 2;
  dirty = true;
  if (result?.matches.length) flyTo(0);
}

function flyTo(index: number): void {
  const match = answer!.matches[index]!;
  shown = index;
  if (answer!.matches.length > 1) found.value = `${index + 1} of ${answer!.matches.length}`;
  const position = viewFromEntry(cameras[match.camera]!).position;
  flying = { path: flight(walker, position, match.centre), start: performance.now() };
}

find("#search").addEventListener("submit", (event) => {
  event.preventDefault();
  asking.abort();
  asking = new AbortController();
  const { signal } = asking;
  const text = query.value.trim();
  if (!text) return show(undefined);
  found.value = "Searching…";
  search(text, signal).then(show, (error: Error) => {
    if (!signal.aborted) found.value = error.message;
  });
});
next.addEventListener("click", () => flyTo((shown + 1) % answer!.matches.length));
window.addEventListener("keydown", (event) => {
  if (event.key === "Escape") {
    asking.abort();
    query.value = "";
    show(undefined);
    canvas.focus();
  } else if (event.key === "/" && document.activeElement !== query) {
    event.preventDefault();
    query.focus();
  }
});

const input = find<HTMLInputElement>("#files");
input.addEventListener("change", () => {
  openFiles([...(input.files ?? [])]);
  input.value = "";
});
window.addEventListener("dragover", (event) => {
  event.preventDefault();
  document.body.classList.add("dragging");
});
window.addEventListener("dragleave", () => document.body.classList.remove("dragging"));
window.addEventListener("drop", (event) => {
  event.preventDefault();
  document.body.classList.remove("dragging");
  openFiles([...(event.dataTransfer?.files ?? [])]);
});

function start({ device }: { device: GPUDevice }): void {
  const context = canvas.getContext("webgpu")!;
  context.configure({ device, format: navigator.gpu.getPreferredCanvasFormat() });
  void device.lost.then((info) => {
    current = undefined;
    if (info.reason !== "destroyed") say("The GPU stopped responding. Reload the page.");
  });

  new ResizeObserver(() => {
    const limit = device.limits.maxTextureDimension2D;
    const pixels = (size: number) =>
      Math.min(limit, Math.max(1, Math.round(size * devicePixelRatio)));
    canvas.width = pixels(canvas.clientWidth);
    canvas.height = pixels(canvas.clientHeight);
    dirty = true;
  }).observe(canvas);

  let last = performance.now();
  const frame = (now: number) => {
    const seconds = Math.min(0.1, (now - last) / 1000);
    last = now;
    if (flying && controls.active) flying = undefined; // the person takes over
    if (flying) {
      const t = (now - flying.start) / FLIGHT_MS;
      walker.face(...flying.path(Math.max(0, t)));
      if (t >= 1) flying = undefined;
      dirty = true;
    }
    // Nothing is drawn while nothing moves, which saves battery.
    if ((controls.update(seconds) || dirty) && current) {
      dirty = false;
      current.renderer.render(walker.view(canvas.width, canvas.height), context.getCurrentTexture());
    }
    if (current) {
      const t = current.renderer.times; // arrives a few frames later
      const gpu = t ? ` · GPU ${(t.project + t.sort + t.draw).toFixed(1)} ms` : "";
      const text = `${current.label}${gpu}`;
      if (stats.textContent !== text) stats.textContent = text;
    }
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

ready.then(start, (error: Error) => say(error.message));

/** On the web site: a way back, the name of the room, and the credit its licence asks for. */
function introduce({ name, credit, credit_url }: ServedScene): void {
  if (location.pathname.startsWith("/s/")) find<HTMLElement>("#home").hidden = false;
  document.title = `${name} · WorldScan`;
  const link = find<HTMLAnchorElement>("#credit");
  link.hidden = !credit;
  link.textContent = credit ?? "";
  if (credit_url) link.href = credit_url;
}

/** With `worldscan view` or on the web site, the scene comes from the server and can be searched. */
async function openServed(): Promise<void> {
  const served = await servedScene();
  if (!served) return;
  introduce(served);
  say(`Loading ${served.name}…`);
  try {
    const reply = await fetch("api/cameras.json");
    if (!reply.ok) throw new SceneError("cameras.json could not be loaded.");
    const camerasFile = new File([await reply.blob()], "cameras.json");
    // Compact scenes are drawn while they load, so the page needs the address, not the file.
    const from = new URL(`api/${served.file}`, document.baseURI).href;
    await open({ name: served.file, from }, camerasFile, served.search);
  } catch (error) {
    say(error instanceof Error ? error.message : String(error));
  }
}
void openServed();
