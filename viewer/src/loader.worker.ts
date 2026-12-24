/** Parses files away from the page, so that it stays responsive. */
import { parsePly, type Scene } from "./ply";

export type LoaderReply = { scene: Scene } | { error: string };

self.onmessage = async (event: MessageEvent<Blob>) => {
  try {
    const scene = parsePly(await event.data.arrayBuffer());
    const reply: LoaderReply = { scene };
    self.postMessage(reply, { transfer: [scene.splats.buffer, scene.colours.buffer] });
  } catch (error) {
    const reply: LoaderReply = { error: error instanceof Error ? error.message : String(error) };
    self.postMessage(reply);
  }
};
