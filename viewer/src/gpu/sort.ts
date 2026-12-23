import source from "./sort.wgsl?raw";

const BLOCK = 256 * 15; // same as in sort.wgsl
const { STORAGE, COPY_SRC, COPY_DST, UNIFORM } = {
  STORAGE: 0x80, COPY_SRC: 0x4, COPY_DST: 0x8, UNIFORM: 0x40,
}; // prettier-ignore

export interface SortBuffers {
  keys: GPUBuffer;
  values: GPUBuffer;
}

const STEPS = ["histogram", "reduce", "prefix", "spread", "scatter"] as const;
/** Bindings that each step uses. */
const USES = {
  histogram: [0, 1, 3], reduce: [1, 2], prefix: [0, 2], spread: [1, 2], scatter: [0, 1, 3, 4, 5, 6],
}; // prettier-ignore

/** Sorts `count` 32-bit keys by the given bytes, with one value attached to each key. */
export class RadixSorter {
  readonly input: SortBuffers;
  readonly output: SortBuffers;
  private readonly blocks: number;
  private readonly passes: { pipeline: GPUComputePipeline; group: GPUBindGroup; size: number }[] =
    [];
  private readonly owned: GPUBuffer[] = [];

  private constructor(
    device: GPUDevice,
    readonly count: number,
    shifts: number[],
    pipelines: Record<(typeof STEPS)[number], GPUComputePipeline>,
  ) {
    this.blocks = Math.max(1, Math.ceil(count / BLOCK));
    const buffer = (words: number, usage: number) => {
      const made = device.createBuffer({ size: Math.max(16, words * 4), usage });
      this.owned.push(made);
      return made;
    };
    const pair = (): SortBuffers => ({
      keys: buffer(count, STORAGE | COPY_SRC | COPY_DST),
      values: buffer(count, STORAGE | COPY_SRC | COPY_DST),
    });
    const sides = [pair(), pair()];
    const table = buffer(256 * this.blocks, STORAGE);
    const sums = buffer(this.blocks, STORAGE);
    shifts.forEach((shift, index) => {
      const params = buffer(4, UNIFORM | COPY_DST);
      device.queue.writeBuffer(params, 0, new Uint32Array([shift, count, this.blocks, 0]));
      const [from, to] = [sides[index % 2]!, sides[(index + 1) % 2]!];
      const all = [params, table, sums, from.keys, from.values, to.keys, to.values];
      for (const step of STEPS) {
        const pipeline = pipelines[step];
        const group = device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries: USES[step].map((binding) => ({
            binding,
            resource: { buffer: all[binding]! },
          })),
        });
        this.passes.push({ pipeline, group, size: step === "prefix" ? 1 : this.blocks });
      }
    });
    this.input = sides[0]!;
    this.output = sides[shifts.length % 2]!;
  }

  static async create(device: GPUDevice, count: number, shifts: number[]): Promise<RadixSorter> {
    const module = device.createShaderModule({ code: source, label: "sort" });
    const made = await Promise.all(
      STEPS.map((entryPoint) =>
        device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint } }),
      ),
    );
    const pipelines = Object.fromEntries(STEPS.map((step, i) => [step, made[i]!]));
    return new RadixSorter(
      device, count, shifts, pipelines as Record<(typeof STEPS)[number], GPUComputePipeline>,
    ); // prettier-ignore
  }

  encode(pass: GPUComputePassEncoder): void {
    for (const { pipeline, group, size } of this.passes) {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(size);
    }
  }

  destroy(): void {
    for (const buffer of this.owned) buffer.destroy();
  }
}
