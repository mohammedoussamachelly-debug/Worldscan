import { describe, expect, test } from "vitest";
import { parsePly, SPLAT_FLOATS, toHalf } from "../../src/ply";

const NAMES = [
  "x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
  "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3",
]; // prettier-ignore

function ply(rows: number[][], names = NAMES, format = "binary_little_endian"): ArrayBuffer {
  const header = [
    "ply", `format ${format} 1.0`, `element vertex ${rows.length}`,
    ...names.map((n) => `property float ${n}`), "end_header", "",
  ].join("\n"); // prettier-ignore
  const head = new TextEncoder().encode(header);
  const bytes = new Uint8Array(head.length + rows.length * names.length * 4);
  bytes.set(head);
  const view = new DataView(bytes.buffer, head.length);
  rows.flat().forEach((value, i) => view.setFloat32(i * 4, value, true));
  return bytes.buffer;
}

// Turned 90 degrees around z, so that its x and y sizes swap.
const ROW = [1, 2, 3, 0.5, -1, 0.25, 0, Math.log(2), Math.log(3), Math.log(4), 1, 0, 0, 1];

describe("toHalf", () => {
  test.each([
    [0, 0], [1, 0x3c00], [-2, 0xc000], [65504, 0x7bff], [1e9, 0x7bff], [2 ** -24, 1],
    [2 ** -25, 0], [2 ** -14, 0x0400], [0.333251953125, 0x3555], [1 + 2 ** -11, 0x3c00],
    [1 + 3 * 2 ** -11, 0x3c02],
  ])("%f", (value, bits) => expect(toHalf(value)).toBe(bits)); // prettier-ignore
});

describe("parsePly", () => {
  test("reads position, opacity and covariance", () => {
    const scene = parsePly(ply([ROW]));
    const expected = [1, 2, 3, 0.5, 9, 0, 0, 4, 0, 16];
    expect(scene.splats).toHaveLength(SPLAT_FLOATS);
    expected.forEach((value, i) => expect(scene.splats[i]).toBeCloseTo(value, 5));
    expect([...scene.colours]).toEqual([0x3800 | (0xbc00 << 16) | 0, 0x3400].map((v) => v >>> 0));
  });

  test("puts the colours of each coefficient together", () => {
    const names = [...NAMES, ...Array.from({ length: 9 }, (_, i) => `f_rest_${i}`)];
    const scene = parsePly(ply([[...ROW, 1, 2, 3, 4, 5, 6, 7, 8, 9]], names));
    const halves = new Uint16Array(scene.colours.buffer);
    expect(scene.coefficients).toBe(4);
    expect([...halves.slice(3)]).toEqual([1, 4, 7, 2, 5, 8, 3, 6, 9].map(toHalf));
  });

  test("explains what is wrong with a file", () => {
    const text = (s: string) => new TextEncoder().encode(s).buffer as ArrayBuffer;
    expect(() => parsePly(text("hello"))).toThrow("not a .ply");
    expect(() => parsePly(text("ply\nformat ascii 1.0\n"))).toThrow("incomplete");
    expect(() => parsePly(ply([ROW], NAMES, "ascii"))).toThrow("little-endian");
    expect(() => parsePly(ply([ROW]).slice(0, -4))).toThrow("cut short");
    expect(() => parsePly(ply([]))).toThrow("empty");
    expect(() => parsePly(ply([ROW.slice(1)], NAMES.slice(1)))).toThrow("x is missing");
    expect(() => parsePly(ply([ROW.with(4, Number.NaN)]))).toThrow("invalid value");
    expect(() => parsePly(ply([[...ROW, 1]], [...NAMES, "f_rest_0"]))).toThrow("colour values");
  });
});
