/** Camera poses, in the same convention as the pipeline: x right, y down, z forward. */

export type Vec3 = [number, number, number];

export const add = (a: Vec3, b: Vec3, scale = 1): Vec3 => [
  a[0] + b[0] * scale, a[1] + b[1] * scale, a[2] + b[2] * scale,
]; // prettier-ignore
export const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a: Vec3, b: Vec3): Vec3 => [
  a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0],
]; // prettier-ignore
export function normalise(a: Vec3): Vec3 {
  const length = Math.hypot(...a);
  return length > 0 ? [a[0] / length, a[1] / length, a[2] / length] : [0, 0, 1];
}
/** Rotate v around a unit axis (Rodrigues). */
export function rotate(v: Vec3, axis: Vec3, angle: number): Vec3 {
  const [c, s] = [Math.cos(angle), Math.sin(angle)];
  return add(add([v[0] * c, v[1] * c, v[2] * c], cross(axis, v), s), axis, dot(axis, v) * (1 - c));
}

/** What the renderer needs. The matrix is world-to-camera, row by row. */
export interface View {
  rows: [Vec3, Vec3, Vec3];
  position: Vec3;
  fx: number;
  fy: number;
  cx: number;
  cy: number;
  width: number;
  height: number;
}

/** One entry of the cameras.json that `worldscan poses` writes. */
export interface CameraEntry {
  width: number;
  height: number;
  fx: number;
  fy: number;
  cx: number;
  cy: number;
  world_to_camera: number[][];
}

export function viewFromEntry(entry: CameraEntry): View {
  const m = entry.world_to_camera;
  const rows = [0, 1, 2].map((r) => m[r]!.slice(0, 3)) as [Vec3, Vec3, Vec3];
  const t = [0, 1, 2].map((r) => m[r]![3]!) as Vec3;
  const position = [0, 1, 2].map(
    (c) => -(rows[0][c]! * t[0] + rows[1][c]! * t[1] + rows[2][c]! * t[2]),
  ) as Vec3;
  const { fx, fy, cx, cy, width, height } = entry;
  return { rows, position, fx, fy, cx, cy, width, height };
}

const FIELD_OF_VIEW = 65; // degrees, along the longer side of the window

/** The lens of the viewer, for a window of this size. */
export function lens(width: number, height: number): Omit<View, "rows" | "position"> {
  const focal = (0.5 * Math.max(width, height)) / Math.tan((FIELD_OF_VIEW * Math.PI) / 360);
  return { fx: focal, fy: focal, cx: width / 2, cy: height / 2, width, height };
}

/** A smooth way from one place and target to another, over 0..1. */
export function flight(from: Walker, position: Vec3, target: Vec3): (t: number) => [Vec3, Vec3] {
  const start = from.position;
  // Look at a point as far away as the target is, so that the turn is even.
  const aim = add(start, from.forward, Math.hypot(...add(target, start, -1)));
  const between = (a: Vec3, b: Vec3, t: number) => add(a, add(b, a, -1), t);
  return (t) => {
    const s = t >= 1 ? 1 : t * t * (3 - 2 * t);
    return [between(start, position, s), between(aim, target, s)];
  };
}

const STEEPEST = Math.cos((3 * Math.PI) / 180);

/** A person walking through the scene: a position, a direction, and which way is up. */
export class Walker {
  position: Vec3 = [0, 0, 0];
  forward: Vec3 = [0, 0, 1];
  up: Vec3 = [0, -1, 0]; // y points down in COLMAP scenes

  get right(): Vec3 {
    return normalise(cross(this.forward, this.up));
  }

  look(yaw: number, pitch: number): void {
    this.forward = normalise(rotate(this.forward, this.up, yaw));
    const tilted = normalise(rotate(this.forward, this.right, pitch));
    if (Math.abs(dot(tilted, this.up)) < STEEPEST) this.forward = tilted;
  }

  /** Tilt the world, for scenes that were reconstructed at an angle. */
  roll(angle: number): void {
    this.up = normalise(rotate(this.up, this.forward, angle));
  }

  move(right: number, up: number, forward: number): void {
    this.position = add(this.position, this.right, right);
    this.position = add(this.position, this.up, up);
    this.position = add(this.position, this.forward, forward);
  }

  /** Start where the video started, with the average "up" of all its frames. */
  startFrom(cameras: CameraEntry[]): void {
    const first = viewFromEntry(cameras[0]!);
    const down = cameras.reduce<Vec3>((sum, c) => add(sum, viewFromEntry(c).rows[1]), [0, 0, 0]);
    this.position = first.position;
    this.forward = first.rows[2];
    this.up = normalise([-down[0], -down[1], -down[2]]);
  }

  /** Go to a place and look at a point, all at once or as one step of a flight. */
  face(position: Vec3, target: Vec3): void {
    this.position = position;
    const direction = normalise(add(target, position, -1));
    if (Math.abs(dot(direction, this.up)) < STEEPEST) this.forward = direction;
  }

  view(width: number, height: number): View {
    const right = this.right;
    const rows: View["rows"] = [right, cross(this.forward, right), this.forward];
    return { rows, position: this.position, ...lens(width, height) };
  }
}
