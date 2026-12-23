import { expect, test } from "vitest";
import { decodeBits } from "../../src/search";
import { flight, type Vec3, Walker } from "../../src/view";

test("bits are decoded in the order of the Gaussians", () => {
  const bytes = [0b1, 0b10000000, 0, 0, 0b100];
  const words = decodeBits(btoa(String.fromCharCode(...bytes)));
  const set = Array.from({ length: 64 }, (_, i) => i).filter((i) => (words[i >> 5]! >>> (i & 31)) & 1);
  expect(set).toEqual([0, 15, 34]);
});

test("a flight starts at the current view and ends facing the target", () => {
  const walker = new Walker();
  walker.look(0.7, 0.2);
  const [forward, position]: Vec3[] = [walker.forward, [2, -1, 3]];
  const target: Vec3 = [2, -0.5, 7];
  const path = flight(walker, position!, target);
  walker.face(...path(0));
  walker.forward.forEach((v, k) => expect(v).toBeCloseTo(forward![k]!, 6));
  walker.face(...path(1.3)); // the last frame usually comes a little late
  expect(walker.position).toEqual(position);
  const length = Math.hypot(0.5, 4);
  [0, 0.5 / length, 4 / length].forEach((v, k) => expect(walker.forward[k]).toBeCloseTo(v, 6));
});
