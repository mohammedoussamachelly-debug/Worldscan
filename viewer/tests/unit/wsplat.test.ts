import { gzipSync } from "node:zlib";
import { describe, expect, it } from "vitest";
import { readWsplat } from "../../src/wsplat";

/** Two Gaussians without view-dependent colour, in two layers. */
function file(change: (header: Record<string, unknown>) => void = () => {}): Uint8Array {
  const layer = (x: number) => {
    const limits = new Float32Array(18);
    limits[0] = x; // lowest and highest position are equal
    limits[3] = x;
    // The columns of `limits` store all first bytes, then all second bytes: with one block
    // that is the usual order. Then position, scale, colour, opacity and rotation.
    const rest = new Uint8Array(17);
    rest[12] = 255;
    rest.set([0, 2, 8, 32], 13); // three times 512: almost no rotation
    return gzipSync(Buffer.concat([new Uint8Array(limits.buffer), rest]));
  };
  const layers = [layer(1), layer(2)];
  const header = {
    count: 2,
    block: 256,
    coefficients: 1,
    codebook: { entries: 0, limit: 0, bytes: 0 },
    layers: layers.map((l) => ({ count: 1, bytes: l.length })),
  };
  change(header);
  const text = Buffer.from(JSON.stringify(header));
  const length = Buffer.alloc(4);
  length.writeUInt32LE(text.length);
  return Buffer.concat([Buffer.from("WSPLAT01"), length, text, ...layers]);
}

/** The bytes in pieces of `size`, as a slow connection would deliver them. */
function stream(bytes: Uint8Array, size = 7): ReadableStream<Uint8Array> {
  let at = 0;
  return new ReadableStream({
    pull(controller) {
      if (at >= bytes.length) return controller.close();
      controller.enqueue(new Uint8Array(bytes.subarray(at, at + size)));
      at += size;
    },
  });
}

async function readAll(bytes: Uint8Array) {
  const steps = [];
  for await (const { scene, ready } of readWsplat(stream(bytes)))
    steps.push({ ready, count: scene.count, x: [...scene.splats].filter((_, i) => i % 10 === 0) });
  return steps;
}

describe("readWsplat", () => {
  it("gives the scene layer by layer", async () => {
    expect(await readAll(file())).toEqual([
      { ready: 1, count: 2, x: [1, 0] },
      { ready: 2, count: 2, x: [1, 2] },
    ]);
  });

  it("refuses files that are not complete", async () => {
    await expect(readAll(file().subarray(0, -5))).rejects.toThrow("cut short");
  });

  it("refuses other files", async () => {
    await expect(readAll(Buffer.from("ply\nformat binary"))).rejects.toThrow("not a .wsplat");
  });

  it.each([
    ["too many Gaussians", { count: 1e12 }],
    ["layers that do not add up", { count: 3 }],
    ["an unknown number of coefficients", { coefficients: 7 }],
    ["no codebook", { codebook: null }],
  ])("refuses a header with %s", async (_, change) => {
    await expect(readAll(file((h) => Object.assign(h, change)))).rejects.toThrow("not valid");
  });

  it("refuses a layer with fewer Gaussians than promised", async () => {
    const change = (h: Record<string, unknown>) => {
      h.count = 3;
      (h.layers as { count: number }[])[1]!.count = 2;
    };
    await expect(readAll(file(change))).rejects.toThrow("damaged");
  });
});
