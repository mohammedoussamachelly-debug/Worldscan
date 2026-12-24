/** Talks to the local server of `worldscan view`, when the page was opened from it. */
import type { Vec3 } from "./view";

export interface Match {
  score: number;
  centre: Vec3;
  /** Index in cameras.json of the best place to look from. */
  camera: number;
  gaussians: number;
}

export interface Answer {
  query: string;
  confidence: number;
  matches: Match[];
  /** One bit per Gaussian. */
  highlight: Uint32Array<ArrayBuffer>;
}

export interface ServedScene {
  name: string;
  /** scene.wsplat when it exists, else scene.ply. */
  file: string;
  search: boolean;
  /** Who made the photos, on the web site. */
  credit?: string | null;
  credit_url?: string | null;
}

/** The scene of the server, or undefined when the page is opened without one. */
export async function servedScene(): Promise<ServedScene | undefined> {
  try {
    const reply = await fetch("api/scene");
    const json = reply.ok && reply.headers.get("content-type")?.startsWith("application/json");
    return json ? ((await reply.json()) as ServedScene) : undefined;
  } catch {
    return undefined;
  }
}

/** Decode the bits that the server sends, padded to whole 32-bit words. */
export function decodeBits(text: string): Uint32Array<ArrayBuffer> {
  const bytes = atob(text);
  const words = new Uint32Array(Math.ceil(bytes.length / 4));
  for (let i = 0; i < bytes.length; i++) words[i >> 2]! |= bytes.charCodeAt(i) << (8 * (i & 3));
  return words;
}

export async function search(query: string, signal: AbortSignal): Promise<Answer> {
  const reply = await fetch(`api/search?q=${encodeURIComponent(query)}`, { signal });
  if (reply.status === 429) throw new Error("Too many searches. Wait a minute and try again.");
  if (reply.status === 503)
    throw new Error("Search is still being prepared (a 600 MB download). Look around, and try again in a few minutes.");
  if (!reply.ok) throw new Error("The search did not work. Is the server still running?");
  const answer = await reply.json();
  return { ...answer, highlight: decodeBits(answer.highlight) };
}
