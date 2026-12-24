import type { Walker } from "./view";

const LOOK_KEYS: Record<string, [number, number]> = {
  ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1],
}; // prettier-ignore
const MOVE_KEYS: Record<string, [number, number, number]> = {
  KeyD: [1, 0, 0], KeyA: [-1, 0, 0], KeyE: [0, 1, 0], KeyQ: [0, -1, 0], KeyW: [0, 0, 1],
  KeyS: [0, 0, -1],
}; // prettier-ignore

/** Mouse, touch and keyboard. Keys are read by position, so AZERTY works too. */
export class Controls {
  /** Scene units per second. */
  speed = 1;
  private readonly held = new Set<string>();
  private readonly pointers = new Map<number, [number, number]>();
  private changed = true;

  constructor(canvas: HTMLCanvasElement, private readonly walker: Walker) {
    canvas.addEventListener("pointerdown", (event) => {
      canvas.setPointerCapture(event.pointerId);
      this.pointers.set(event.pointerId, [event.clientX, event.clientY]);
    });
    canvas.addEventListener("pointermove", (event) => {
      const last = this.pointers.get(event.pointerId);
      if (!last) return;
      const [dx, dy] = [event.clientX - last[0], event.clientY - last[1]];
      this.pointers.set(event.pointerId, [event.clientX, event.clientY]);
      if (this.pointers.size === 1) walker.look(-dx * 0.003, dy * 0.003);
      else walker.move(0, 0, (-dy * 0.01 * this.speed) / this.pointers.size);
      this.changed = true;
    });
    for (const name of ["pointerup", "pointercancel"] as const)
      canvas.addEventListener(name, (event) => this.pointers.delete(event.pointerId));
    canvas.addEventListener(
      "wheel",
      (event) => {
        event.preventDefault();
        this.speed *= Math.exp(-Math.sign(event.deltaY) * 0.15);
      },
      { passive: false },
    );
    window.addEventListener("keydown", (event) => {
      if (event.target instanceof HTMLInputElement) return; // typing, not walking
      if (!event.ctrlKey && !event.metaKey && !event.altKey) this.held.add(event.code);
    });
    window.addEventListener("keyup", (event) => this.held.delete(event.code));
    window.addEventListener("blur", () => this.held.clear());
  }

  /** Whether the person is steering right now. */
  get active(): boolean {
    return this.pointers.size > 0 || this.held.size > 0;
  }

  /** Apply the held keys. Returns whether the view changed since the last call. */
  update(seconds: number): boolean {
    const step = this.speed * seconds;
    for (const code of this.held) {
      const move = MOVE_KEYS[code];
      const look = LOOK_KEYS[code];
      if (move) this.walker.move(move[0] * step, move[1] * step, move[2] * step);
      else if (look) this.walker.look(-look[0] * seconds * 1.5, look[1] * seconds * 1.5);
      else if (code === "KeyZ") this.walker.roll(-seconds * 0.5);
      else if (code === "KeyX") this.walker.roll(seconds * 0.5);
      else continue;
      this.changed = true;
    }
    const changed = this.changed;
    this.changed = false;
    return changed;
  }
}
