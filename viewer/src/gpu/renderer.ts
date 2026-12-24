import { colourWords, type SceneInfo, SceneError, type ScenePart, SPLAT_FLOATS } from "../ply";
import type { View } from "../view";
import drawSource from "./draw.wgsl?raw";
import projectSource from "./project.wgsl?raw";
import { RadixSorter } from "./sort";

/**
 * Blending many thin layers needs more precision than 8 bits. With 16-bit floats the GPU
 * still rounds each layer down, which darkens the image by about half an 8-bit step.
 */
export type ImageFormat = "rgba16float" | "rgba32float";
/** Depth keys have 24 bits, so three passes are enough. */
const KEY_BYTES = [0, 8, 16];

/** Milliseconds the GPU spent on each part of a frame. */
export interface GpuTimes {
  project: number;
  sort: number;
  draw: number;
}

export async function openDevice(): Promise<{ device: GPUDevice; name: string }> {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter)
    throw new SceneError("This browser has no WebGPU. Use a recent Chrome, Edge, Firefox or Safari.");
  const device = await adapter.requestDevice({
    requiredFeatures: (["timestamp-query", "float32-blendable"] as const).filter((feature) =>
      adapter.features.has(feature),
    ),
    requiredLimits: {
      maxBufferSize: adapter.limits.maxBufferSize,
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
    },
  });
  const { vendor, architecture, device: model, description } = adapter.info;
  return { device, name: description || [vendor, architecture, model].filter(Boolean).join(" ") };
}

interface Pipelines {
  project: GPUComputePipeline;
  draw: GPURenderPipeline;
  show: GPURenderPipeline;
}

export class Renderer {
  times: GpuTimes | undefined;
  private image: GPUTexture | undefined;
  private showGroup: GPUBindGroup | undefined;
  private readonly owned: GPUBuffer[] = [];
  private readonly cameraData = new ArrayBuffer(112);
  private readonly camera: GPUBuffer;
  private readonly size: GPUBuffer;
  private readonly arguments: GPUBuffer;
  private readonly highlighted: GPUBuffer;
  private highlighting = false;
  private readonly splats: GPUBuffer;
  private readonly colours: GPUBuffer;
  private loaded = 0;
  private readonly projectGroup: GPUBindGroup;
  private readonly drawGroup: GPUBindGroup;
  private readonly queries: { set: GPUQuerySet; resolve: GPUBuffer; read: GPUBuffer } | undefined;
  private reading = false;

  private constructor(
    private readonly device: GPUDevice,
    private readonly scene: SceneInfo,
    private readonly pipelines: Pipelines,
    private readonly sorter: RadixSorter,
    private readonly imageFormat: ImageFormat,
  ) {
    const buffer = (size: number, usage: number) => {
      const made = device.createBuffer({ size, usage });
      this.owned.push(made);
      return made;
    };
    const { STORAGE, UNIFORM, COPY_DST, COPY_SRC, INDIRECT, QUERY_RESOLVE, MAP_READ } =
      GPUBufferUsage;
    const { count, coefficients } = scene;
    this.splats = buffer(count * SPLAT_FLOATS * 4, STORAGE | COPY_DST);
    this.colours = buffer(count * colourWords(coefficients) * 4, STORAGE | COPY_DST);
    const projected = buffer(count * 32, STORAGE);
    this.camera = buffer(this.cameraData.byteLength, UNIFORM | COPY_DST);
    this.size = buffer(16, UNIFORM | COPY_DST);
    this.highlighted = buffer(Math.ceil(count / 32) * 4, STORAGE | COPY_DST);
    this.arguments = buffer(16, STORAGE | INDIRECT | COPY_DST | COPY_SRC);

    const group = (pipeline: GPUPipelineBase, buffers: GPUBuffer[]) =>
      device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: buffers.map((b, binding) => ({ binding, resource: { buffer: b } })),
      });
    const { input, output } = sorter;
    this.projectGroup = group(pipelines.project, [
      this.camera, this.splats, this.colours, projected, input.keys, input.values, this.arguments,
      this.highlighted,
    ]); // prettier-ignore
    this.drawGroup = group(pipelines.draw, [this.size, projected, output.values]);
    if (device.features.has("timestamp-query"))
      this.queries = {
        set: device.createQuerySet({ type: "timestamp", count: 6 }),
        resolve: buffer(48, QUERY_RESOLVE | COPY_SRC),
        read: buffer(48, MAP_READ | COPY_DST),
      };
  }

  static async create(
    device: GPUDevice,
    scene: SceneInfo,
    canvasFormat: GPUTextureFormat,
    imageFormat: ImageFormat = "rgba16float",
  ): Promise<Renderer> {
    const largest = scene.count * Math.max(SPLAT_FLOATS, colourWords(scene.coefficients)) * 4;
    if (largest > Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize))
      throw new SceneError(
        `This scene has ${scene.count.toLocaleString("en")} Gaussians, more than this GPU accepts.`,
      );
    device.pushErrorScope("out-of-memory");
    const project = device.createShaderModule({ code: projectSource, label: "project" });
    const draw = device.createShaderModule({ code: drawSource, label: "draw" });
    const over: GPUBlendComponent = { srcFactor: "one", dstFactor: "one-minus-src-alpha" };
    const [projectPipeline, drawPipeline, showPipeline, sorter] = await Promise.all([
      device.createComputePipelineAsync({
        layout: "auto",
        compute: { module: project, entryPoint: "project" },
      }),
      device.createRenderPipelineAsync({
        layout: "auto",
        vertex: { module: draw, entryPoint: "corner" },
        fragment: {
          module: draw,
          entryPoint: "blend",
          targets: [{ format: imageFormat, blend: { color: over, alpha: over } }],
        },
        primitive: { topology: "triangle-strip" },
      }),
      device.createRenderPipelineAsync({
        layout: "auto",
        vertex: { module: draw, entryPoint: "cover" },
        fragment: { module: draw, entryPoint: "show", targets: [{ format: canvasFormat }] },
      }),
      RadixSorter.create(device, scene.count, KEY_BYTES),
    ]);
    const renderer = new Renderer(
      device,
      scene,
      { project: projectPipeline, draw: drawPipeline, show: showPipeline },
      sorter,
      imageFormat,
    );
    if (await device.popErrorScope()) {
      renderer.destroy();
      throw new SceneError("The GPU has not enough free memory for this scene.");
    }
    return renderer;
  }

  /** Add Gaussians to the image. Parts must come in order. */
  append({ first, splats, colours }: ScenePart): void {
    if (first !== this.loaded) throw new Error("A part of the scene is missing.");
    const words = colourWords(this.scene.coefficients);
    this.device.queue.writeBuffer(this.splats, first * SPLAT_FLOATS * 4, splats);
    this.device.queue.writeBuffer(this.colours, first * words * 4, colours);
    this.loaded = first + splats.length / SPLAT_FLOATS;
  }

  /** Show some Gaussians in colour and the others dark. One bit each; nothing to stop. */
  highlight(bits?: Uint32Array<ArrayBuffer>): void {
    this.highlighting = bits !== undefined;
    if (bits) this.device.queue.writeBuffer(this.highlighted, 0, bits);
  }

  private writeCamera(view: View): void {
    const floats = new Float32Array(this.cameraData);
    const words = new Uint32Array(this.cameraData);
    const { rows, position: p } = view;
    for (let c = 0; c < 3; c++) for (let r = 0; r < 3; r++) floats[c * 4 + r] = rows[r]![c]!;
    for (let r = 0; r < 3; r++)
      floats[12 + r] = -(rows[r]![0] * p[0] + rows[r]![1] * p[1] + rows[r]![2] * p[2]);
    floats[15] = 1;
    floats.set(p, 16);
    words[19] = this.loaded;
    floats.set([view.fx, view.fy, view.cx, view.cy, view.width, view.height], 20);
    words[26] = this.scene.coefficients;
    words[27] = this.highlighting ? 1 : 0;
    this.device.queue.writeBuffer(this.camera, 0, this.cameraData);
    this.device.queue.writeBuffer(this.size, 0, new Float32Array([view.width, view.height, 0, 0]));
    this.device.queue.writeBuffer(this.arguments, 0, new Uint32Array([4, 0, 0, 0]));
  }

  private target(width: number, height: number): GPUTexture {
    if (this.image?.width !== width || this.image.height !== height) {
      this.image?.destroy();
      this.image = this.device.createTexture({
        size: [width, height],
        format: this.imageFormat,
        usage:
          GPUTextureUsage.RENDER_ATTACHMENT |
          GPUTextureUsage.TEXTURE_BINDING |
          GPUTextureUsage.COPY_SRC,
      });
      this.showGroup = this.device.createBindGroup({
        layout: this.pipelines.show.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: this.image.createView() }],
      });
    }
    return this.image;
  }

  /** Draw one frame. Without a canvas texture, the image only stays on the GPU. */
  render(view: View, canvas?: GPUTexture): void {
    this.writeCamera(view);
    const image = this.target(view.width, view.height);
    const encoder = this.device.createCommandEncoder();
    const timed = this.queries && !this.reading ? this.queries : undefined;
    const stamps = (first: number) =>
      timed && {
        timestampWrites: {
          querySet: timed.set,
          beginningOfPassWriteIndex: first,
          endOfPassWriteIndex: first + 1,
        },
      };

    const project = encoder.beginComputePass({ ...stamps(0) });
    project.setPipeline(this.pipelines.project);
    project.setBindGroup(0, this.projectGroup);
    project.dispatchWorkgroups(Math.ceil(this.scene.count / 256));
    project.end();

    const sort = encoder.beginComputePass({ ...stamps(2) });
    this.sorter.encode(sort);
    sort.end();

    const draw = encoder.beginRenderPass({
      colorAttachments: [{ view: image.createView(), loadOp: "clear", storeOp: "store" }],
      ...stamps(4),
    });
    draw.setPipeline(this.pipelines.draw);
    draw.setBindGroup(0, this.drawGroup);
    draw.drawIndirect(this.arguments, 0);
    draw.end();

    if (canvas) {
      const show = encoder.beginRenderPass({
        colorAttachments: [{ view: canvas.createView(), loadOp: "clear", storeOp: "store" }],
      });
      show.setPipeline(this.pipelines.show);
      show.setBindGroup(0, this.showGroup!);
      show.draw(3);
      show.end();
    }
    if (timed) {
      encoder.resolveQuerySet(timed.set, 0, 6, timed.resolve, 0);
      encoder.copyBufferToBuffer(timed.resolve, 0, timed.read, 0, 48);
    }
    this.device.queue.submit([encoder.finish()]);
    if (timed) void this.readTimes(timed.read);
  }

  private async readTimes(buffer: GPUBuffer): Promise<void> {
    this.reading = true;
    try {
      await buffer.mapAsync(GPUMapMode.READ);
      const t = new BigUint64Array(buffer.getMappedRange());
      const between = (i: number) => Number(t[i + 1]! - t[i]!) / 1e6;
      this.times = { project: between(0), sort: between(2), draw: between(4) };
      buffer.unmap();
      this.reading = false;
    } catch {
      // The scene was closed while the times were on their way.
    }
  }

  /** The last image, red, green, blue and coverage, for tests. */
  async readImage(): Promise<{ pixels: Float32Array; visible: number }> {
    const { width, height } = this.image!;
    const Floats = this.imageFormat === "rgba16float" ? Float16Array : Float32Array;
    const pixelBytes = 4 * Floats.BYTES_PER_ELEMENT;
    const rowBytes = Math.ceil((width * pixelBytes) / 256) * 256;
    const usage = GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ;
    const buffer = this.device.createBuffer({ size: rowBytes * height + 16, usage });
    const encoder = this.device.createCommandEncoder();
    encoder.copyTextureToBuffer(
      { texture: this.image! },
      { buffer, bytesPerRow: rowBytes },
      [width, height],
    );
    encoder.copyBufferToBuffer(this.arguments, 0, buffer, rowBytes * height, 16);
    this.device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const mapped = buffer.getMappedRange();
    const pixels = new Float32Array(width * height * 4);
    for (let y = 0; y < height; y++)
      pixels.set(new Floats(mapped, y * rowBytes, width * 4), y * width * 4);
    const visible = new Uint32Array(mapped, rowBytes * height, 4)[1]!;
    buffer.destroy();
    return { pixels, visible };
  }

  destroy(): void {
    for (const buffer of this.owned) buffer.destroy();
    this.sorter.destroy();
    this.image?.destroy();
    this.queries?.set.destroy();
  }
}
