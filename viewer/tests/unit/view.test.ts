import { expect, test } from "vitest";
import { cross, dot, type Vec3, viewFromEntry, Walker } from "../../src/view";

const close = (a: number[], b: number[]) =>
  a.forEach((value, i) => expect(value).toBeCloseTo(b[i]!, 6));

test("a walker's view is a right-handed rotation with y pointing down", () => {
  const walker = new Walker();
  walker.look(0.7, 0.4);
  const [x, y, z] = walker.view(640, 480).rows;
  close(cross(x, y), z);
  expect(dot(x, y)).toBeCloseTo(0);
  expect(dot(y, walker.up)).toBeLessThan(0);
});

test("positive yaw turns left and positive pitch looks up", () => {
  const walker = new Walker();
  walker.look(0.1, 0);
  expect(walker.forward[0]).toBeLessThan(0);
  walker.look(0, 0.1);
  expect(dot(walker.forward, walker.up)).toBeGreaterThan(0);
});

test("looking up stops before the vertical", () => {
  const walker = new Walker();
  for (let i = 0; i < 100; i++) walker.look(0, 0.1);
  expect(Math.abs(dot(walker.forward, walker.up))).toBeLessThan(0.9999);
});

test("starts at the first camera", () => {
  const matrix = [[0, 0, -1, 1], [0, 1, 0, 2], [1, 0, 0, 3], [0, 0, 0, 1]]; // prettier-ignore
  const entry = { width: 4, height: 2, fx: 3, fy: 3, cx: 2, cy: 1, world_to_camera: matrix };
  const position: Vec3 = [-3, -2, 1];
  close(viewFromEntry(entry).position, position);
  const walker = new Walker();
  walker.startFrom([entry]);
  close(walker.position, position);
  close(walker.forward, [1, 0, 0]);
  close(walker.up, [0, -1, 0]);
  close(walker.view(4, 2).rows.flat(), viewFromEntry(entry).rows.flat());
});
