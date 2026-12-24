/** Read Gaussian .ply files and convert them to the layout the GPU uses. */

export class SceneError extends Error {}

/** Floats per Gaussian in `splats`: position 3, opacity 1, covariance xx xy xz yy yz zz. */
export const SPLAT_FLOATS = 10;

export interface SceneInfo {
  count: number;
  /** Colour coefficients per channel: 1, 4, 9 or 16. */
  coefficients: number;
  /** Typical distance from the centre of the scene. Sets the walking speed. */
  radius: number;
}

export interface SceneData {
  splats: Float32Array<ArrayBuffer>;
  /** 16-bit floats, two per word: r, g, b of coefficient 0, then of coefficient 1... */
  colours: Uint32Array<ArrayBuffer>;
}

export type Scene = SceneInfo & SceneData;

/** Some Gaussians of a scene, starting at number `first`. */
export type ScenePart = SceneData & { first: number };

export const colourWords = (coefficients: number) => Math.ceil((coefficients * 3) / 2);

const SIZES: Record<string, number> = {
  char: 1, int8: 1, uchar: 1, uint8: 1, short: 2, int16: 2, ushort: 2, uint16: 2,
  int: 4, int32: 4, uint: 4, uint32: 4, float: 4, float32: 4, double: 8, float64: 8,
};
const MAX_HEADER = 64 * 1024;

interface Header {
  count: number;
  stride: number;
  start: number;
  offsets: Map<string, number>;
}

export function readHeader(bytes: Uint8Array): Header {
  const text = new TextDecoder("latin1").decode(bytes.subarray(0, MAX_HEADER));
  const end = /\nend_header\r?\n/.exec(text);
  if (!/^ply\r?\n/.test(text)) throw new SceneError("This is not a .ply file.");
  if (!end) throw new SceneError("The .ply header is incomplete.");

  let count = -1;
  let stride = 0;
  let inVertex = false;
  let littleEndian = false;
  const offsets = new Map<string, number>();
  for (const line of text.slice(0, end.index).split(/\r?\n/)) {
    const [kind, a, b, ...more] = line.trim().split(/\s+/);
    if (kind === "format") littleEndian = a === "binary_little_endian";
    else if (kind === "element") {
      inVertex = a === "vertex";
      if (inVertex) {
        if (!/^\d+$/.test(b ?? "")) throw new SceneError("The .ply header has no valid count.");
        count = Number(b);
      } else if (count < 0) throw new SceneError("The vertex element must come first.");
    } else if (kind === "property" && inVertex) {
      const size = SIZES[a ?? ""];
      if (!size || !b || more.length) throw new SceneError(`Unsupported property: ${line.trim()}`);
      if (offsets.has(b)) throw new SceneError(`The .ply header repeats ${b}.`);
      // Only 32-bit floats are read; other types keep their place in the row.
      offsets.set(b, a === "float" || a === "float32" ? stride : -1);
      stride += size;
    }
  }
  if (!littleEndian) throw new SceneError("Only binary little-endian .ply files are supported.");
  if (count < 0) throw new SceneError("The .ply header has no vertices.");
  return { count, stride, start: end.index + end[0].length, offsets };
}

const floatView = new Float32Array(1);
const bitsView = new Uint32Array(floatView.buffer);

/** Nearest 16-bit float, as bits. Ties go to the even value; too large becomes the maximum. */
export function toHalf(value: number): number {
  floatView[0] = value;
  const bits = bitsView[0]!;
  const sign = (bits >>> 16) & 0x8000;
  const magnitude = bits & 0x7fffffff;
  if (magnitude >= 0x477ff000) return sign | 0x7bff;
  if (magnitude < 0x33000001) return sign;
  // Below the smallest normal 16-bit float, the leading 1 becomes an ordinary bit.
  const tiny = magnitude < 0x38800000;
  const shift = tiny ? 126 - (magnitude >>> 23) : 13;
  const mantissa = tiny ? (magnitude & 0x7fffff) | 0x800000 : magnitude - 0x38000000;
  const kept = mantissa >>> shift;
  const rest = mantissa & ((1 << shift) - 1);
  const half = 1 << (shift - 1);
  const up = rest > half || (rest === half && (kept & 1) === 1) ? 1 : 0;
  return sign | (kept + up);
}

/**
 * Store Gaussian i the way the GPU reads it.
 * v: position 3, opacity 0..1, logarithms of the scales 3, rotation w x y z.
 */
export function writeSplat(splats: Float32Array, i: number, v: ArrayLike<number>): void {
  const at = i * SPLAT_FLOATS;
  for (let k = 0; k < 4; k++) splats[at + k] = v[k]!;
  const [sx, sy, sz] = [Math.exp(2 * v[4]!), Math.exp(2 * v[5]!), Math.exp(2 * v[6]!)];
  const n = Math.hypot(v[7]!, v[8]!, v[9]!, v[10]!) || 1;
  const [w, x, y, z] = [v[7]! / n, v[8]! / n, v[9]! / n, v[10]! / n];
  const m = [
    1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
  ]; // prettier-ignore
  let out = at + 4;
  for (let r = 0; r < 3; r++)
    for (let c = r; c < 3; c++)
      splats[out++] =
        m[r * 3]! * m[c * 3]! * sx +
        m[r * 3 + 1]! * m[c * 3 + 1]! * sy +
        m[r * 3 + 2]! * m[c * 3 + 2]! * sz;
}

export function medianRadius(splats: Float32Array, count: number): number {
  const step = Math.max(1, Math.floor(count / 10_000));
  const axes: number[][] = [[], [], []];
  for (let i = 0; i < count; i += step)
    for (let k = 0; k < 3; k++) axes[k]!.push(splats[i * SPLAT_FLOATS + k]!);
  const middle = (v: number[]) => [...v].sort((a, b) => a - b)[v.length >> 1]!;
  const centre = axes.map(middle);
  const distances = axes[0]!.map((_, i) =>
    Math.hypot(...axes.map((axis, k) => axis[i]! - centre[k]!)),
  );
  return Math.max(middle(distances), 1e-3);
}

export function parsePly(buffer: ArrayBuffer): Scene {
  const { count, stride, start, offsets } = readHeader(new Uint8Array(buffer));
  if (count === 0) throw new SceneError("The scene is empty.");
  if (buffer.byteLength - start < count * stride)
    throw new SceneError("The file is cut short. Download it again.");

  const offset = (name: string) => {
    const at = offsets.get(name);
    if (at === undefined) throw new SceneError(`Not a Gaussian scene: ${name} is missing.`);
    if (at < 0) throw new SceneError(`${name} must be a 32-bit float.`);
    return at;
  };
  let rest = 0;
  while (offsets.has(`f_rest_${rest}`)) rest++;
  const coefficients = rest / 3 + 1;
  if (![1, 4, 9, 16].includes(coefficients))
    throw new SceneError(`Unexpected number of colour values: ${rest}.`);
  const places = ["x", "y", "z", "opacity", "scale_0", "scale_1", "scale_2",
    "rot_0", "rot_1", "rot_2", "rot_3"].map(offset); // prettier-ignore
  const colourPlaces: number[] = [];
  for (let k = 0; k < coefficients; k++)
    for (let c = 0; c < 3; c++)
      colourPlaces.push(offset(k ? `f_rest_${c * (coefficients - 1) + k - 1}` : `f_dc_${c}`));

  const view = new DataView(buffer, start);
  const splats = new Float32Array(count * SPLAT_FLOATS);
  const words = colourWords(coefficients);
  const colours = new Uint32Array(count * words);
  const v = new Float64Array(places.length);
  for (let i = 0; i < count; i++) {
    const row = i * stride;
    let sum = 0;
    for (let k = 0; k < places.length; k++) sum += v[k] = view.getFloat32(row + places[k]!, true);
    for (let k = 0; k < colourPlaces.length; k++) {
      const value = view.getFloat32(row + colourPlaces[k]!, true);
      sum += value;
      colours[i * words + (k >> 1)]! |= toHalf(value) << (16 * (k & 1));
    }
    if (!Number.isFinite(sum)) throw new SceneError(`Gaussian ${i} has an invalid value.`);

    v[3] = 1 / (1 + Math.exp(-v[3]!));
    writeSplat(splats, i, v);
  }
  return { count, coefficients, splats, colours, radius: medianRadius(splats, count) };
}
