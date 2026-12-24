/** Reads scenes away from the page, so that it stays responsive. */
import { colourWords, parsePly, SceneError, type SceneInfo, type ScenePart, SPLAT_FLOATS } from "./ply";
import { readWsplat } from "./wsplat";

/** A file, or an address to load it from. */
export interface LoaderRequest {
  source: Blob | string;
  compact: boolean;
}
export type LoaderReply = { info: SceneInfo; part: ScenePart; done: boolean } | { error: string };

function send(info: SceneInfo, part: ScenePart, done: boolean): void {
  const reply: LoaderReply = { info, part, done };
  self.postMessage(reply, { transfer: [part.splats.buffer, part.colours.buffer] });
}

self.onmessage = async ({ data: { source, compact } }: MessageEvent<LoaderRequest>) => {
  try {
    const file = typeof source === "string" ? await fetch(source) : new Response(source);
    if (!file.ok || !file.body) throw new SceneError("The scene could not be loaded.");
    if (!compact) {
      const { splats, colours, ...info } = parsePly(await file.arrayBuffer());
      return send(info, { first: 0, splats, colours }, true);
    }
    let first = 0;
    for await (const { scene, ready } of readWsplat(file.body)) {
      const { splats, colours, ...info } = scene;
      const words = colourWords(info.coefficients);
      const part = {
        first,
        splats: splats.slice(first * SPLAT_FLOATS, ready * SPLAT_FLOATS),
        colours: colours.slice(first * words, ready * words),
      };
      send(info, part, ready === info.count);
      first = ready;
    }
  } catch (error) {
    const reply: LoaderReply = { error: error instanceof Error ? error.message : String(error) };
    self.postMessage(reply);
  }
};
