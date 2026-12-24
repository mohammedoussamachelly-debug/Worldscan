/** Read .wsplat files, layer by layer while they arrive. The format is in docs/wsplat.md. */
import { colourWords, medianRadius, type Scene, SceneError, SPLAT_FLOATS, toHalf, writeSplat } from "./ply";

const MAGIC = "WSPLAT01";
const MAX_HEADER = 1 << 20;
const MAX_COUNT = 20_000_000;

interface Header {
  count: number;
  block: number;
  coefficients: number;
  codebook: { entries: number; limit: number; bytes: number };
  layers: { count: number; bytes: number }[];
}

/** Hands out exact numbers of bytes from a stream that arrives in pieces of any size. */
class ByteStream {
  private readonly reader: ReadableStreamDefaultReader<Uint8Array>;
  private left = new Uint8Array(0);

  constructor(stream: ReadableStream<Uint8Array>) {
    this.reader = stream.getReader();
  }

  async take(length: number): Promise<Uint8Array<ArrayBuffer>> {
    const out = new Uint8Array(length);
    let at = 0;
    while (at < length) {
      if (!this.left.length) {
        const { done, value } = await this.reader.read();
        if (done) throw new SceneError("The file is cut short. Download it again.");
        this.left = value as Uint8Array<ArrayBuffer>;
      }
      const part = this.left.subarray(0, length - at);
      out.set(part, at);
      at += part.length;
      this.left = this.left.subarray(part.length);
    }
    return out;
  }
}

async function gunzip(bytes: Uint8Array<ArrayBuffer>, expected: number): Promise<Uint8Array> {
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  const out = new Uint8Array(expected);
  let at = 0;
  for (const reader = stream.getReader(); ; ) {
    const { done, value } = await reader.read();
    if (done) break;
    if (at + value.length > expected) throw new SceneError("The .wsplat file is damaged.");
    out.set(value, at);
    at += value.length;
  }
  if (at !== expected) throw new SceneError("The .wsplat file is damaged.");
  return out;
}

function checkHeader(h: Header): void {
  const whole = (v: number, low: number, high: number) => Number.isInteger(v) && v >= low && v <= high;
  const size = 2 ** 31;
  const good =
    whole(h?.count, 1, MAX_COUNT) &&
    whole(h.block, 1, 65536) &&
    [1, 4, 9, 16].includes(h.coefficients) &&
    whole(h.codebook?.entries, h.coefficients > 1 ? 1 : 0, 65536) &&
    whole(h.codebook.bytes, 0, size) &&
    Number.isFinite(h.codebook.limit) &&
    Array.isArray(h.layers) &&
    h.layers.every((l) => whole(l?.count, 1, h.count) && whole(l.bytes, 1, size)) &&
    h.layers.reduce((sum, l) => sum + l.count, 0) === h.count;
  if (!good) throw new SceneError("The header of the .wsplat file is not valid.");
}

const OTHERS = [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]] as const; // prettier-ignore

/**
 * Yields the same scene again after each layer, with more Gaussians filled in. `ready` is how
 * many can be drawn. The arrays have their final size from the start.
 */
export async function* readWsplat(
  stream: ReadableStream<Uint8Array>,
): AsyncGenerator<{ scene: Scene; ready: number }> {
  const bytes = new ByteStream(stream);
  if (new TextDecoder("latin1").decode(await bytes.take(8)) !== MAGIC)
    throw new SceneError("This is not a .wsplat file.");
  const length = new DataView((await bytes.take(4)).buffer).getUint32(0, true);
  if (length > MAX_HEADER) throw new SceneError("The header of the .wsplat file is not valid.");
  let header: Header;
  try {
    header = JSON.parse(new TextDecoder().decode(await bytes.take(length))) as Header;
  } catch (error) {
    throw error instanceof SceneError ? error : new SceneError("The .wsplat file is damaged.");
  }
  checkHeader(header);
  const { count, block, coefficients, codebook } = header;

  // The codebook is turned into 16-bit floats once, instead of for every Gaussian.
  const rest = 3 * (coefficients - 1);
  const book = new Uint16Array(codebook.entries * rest);
  if (codebook.bytes) {
    const packed = await gunzip(await bytes.take(codebook.bytes), book.length);
    for (let k = 0; k < rest; k++)
      for (let e = 0; e < codebook.entries; e++)
        book[e * rest + k] = toHalf(
          (((packed[k * codebook.entries + e]! << 24) >> 24) / 127) * codebook.limit,
        );
  }

  const words = colourWords(coefficients);
  const splats = new Float32Array(count * SPLAT_FLOATS);
  const colours = new Uint32Array(count * words);
  const scene: Scene = { count, coefficients, splats, colours, radius: 1 };
  const v = new Float64Array(11);
  let first = 0;
  for (const layer of header.layers) {
    const n = layer.count;
    const blocks = Math.ceil(n / block);
    const size = blocks * 72 + n * (17 + (rest ? 2 : 0));
    const data = await gunzip(await bytes.take(layer.bytes), size);
    // Columns are stored one after the other, and the bytes of each number apart.
    const byte = (start: number, plane: number, i: number) => data[start + plane * n + i]!;
    const limits = new Float32Array(blocks * 18);
    const raw = new Uint8Array(limits.buffer);
    for (let c = 0; c < 18; c++)
      for (let b = 0; b < 4; b++)
        for (let k = 0; k < blocks; k++) raw[(k * 18 + c) * 4 + b] = data[(c * 4 + b) * blocks + k]!;
    const positions = blocks * 72;
    const scales = positions + 6 * n;
    const base = scales + 3 * n;
    const opacities = base + 3 * n;
    const rotations = opacities + n;
    const members = rotations + 4 * n;

    for (let i = 0; i < n; i++) {
      const row = Math.floor(i / block) * 18;
      const between = (at: number, part: number) =>
        limits[row + at]! + part * (limits[row + at + 3]! - limits[row + at]!);
      const target = (first + i) * words;
      for (let k = 0; k < 3; k++) {
        const low = byte(positions, 2 * k, i);
        v[k] = between(k, (low + 256 * byte(positions, 2 * k + 1, i)) / 65535);
        v[4 + k] = between(6 + k, byte(scales, k, i) / 255);
        const colour = toHalf(between(12 + k, byte(base, k, i) / 255));
        colours[target + (k >> 1)]! |= colour << (16 * (k & 1));
      }
      v[3] = byte(opacities, 0, i) / 255;
      const packed =
        byte(rotations, 0, i) | (byte(rotations, 1, i) << 8) |
        (byte(rotations, 2, i) << 16) | (byte(rotations, 3, i) << 24); // prettier-ignore
      const largest = packed >>> 30;
      let left = 1;
      for (let k = 0; k < 3; k++) {
        const q = ((((packed >>> (20 - 10 * k)) & 1023) / 1023) * 2 - 1) * Math.SQRT1_2;
        v[7 + OTHERS[largest]![k]!] = q;
        left -= q * q;
      }
      v[7 + largest] = Math.sqrt(Math.max(0, left));
      writeSplat(splats, first + i, v);
      if (rest) {
        const entry = (byte(members, 0, i) | (byte(members, 1, i) << 8)) * rest;
        if (entry >= book.length) throw new SceneError("The .wsplat file is damaged.");
        for (let k = 0; k < rest; k++)
          colours[target + ((k + 3) >> 1)]! |= book[entry + k]! << (16 * ((k + 3) & 1));
      }
    }
    first += n;
    if (first === n) scene.radius = medianRadius(splats, n);
    yield { scene, ready: first };
  }
}
