# WorldScan

Film a room with a phone, turn it into a 3D Gaussian Splatting scene, walk
through it in the browser, and search it with text ("red chair").

![Walking through a living room in the browser. A search for "guitar" flies to a small guitar on a shelf, and one for "bicycle" flies to a bicycle.](docs/demo.webp)

*The real viewer, recorded frame by frame. The room is made from 293 photos, not from a video.
Scene made from "berlin" of the [Zip-NeRF dataset](https://smerf-3d.github.io) (Google Research),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changed: turned into 3D Gaussians.*

> **Status: early development.** Reconstruction works on a public benchmark scene
> and on two videos: a sample phone video and a low-resolution video of a room
> ([measured results](benchmarks/README.md)). The browser viewer draws a
> room of one million Gaussians in about 11 ms per frame on a laptop RTX 4050.
> Text search found 13 of 13 test objects in one room, and wrongly found 2 of 13 that
> are not there. Compression makes the room above 21 times smaller
> (248 MB to 11.6 MB) for a loss of 0.14 dB.

## Roadmap

| Stage | Goal | Status |
|---|---|---|
| 1 | Phone video to 3D scene (COLMAP, gsplat) | Done |
| 2 | WebGPU viewer written from scratch | Done |
| 3 | Text search (SAM 2, OpenCLIP) | Done |
| 4 | Scene compression, shown while it loads | In progress |
| 5 | Web app, demo and documentation | Not started |

## Walk through a scene

```
cd viewer
npm install
npm run dev
```

Open the address it prints and drop a `scene.ply` on the page, together with the
`dataset/cameras.json` of its scene folder to start where the video started. Files are
read by the browser and are not uploaded.

## Search a scene

Indexing needs an NVIDIA GPU; 6 GB is enough. Searching runs on the CPU. The models are
downloaded the first time. Install the CUDA build of PyTorch first, then:

```
pip install -e "pipeline[search]"
worldscan index scenes/myroom
cd viewer && npm install && npm run build && cd ..
worldscan view scenes/myroom
```

Open the address it prints and type what you are looking for. The scene folder needs its
`scene.ply` and `dataset/`. The server is only reachable from the same computer.

## Make a scene small

```
worldscan compress scenes/myroom
```

This writes `scene.wsplat` next to `scene.ply` and changes nothing else. The viewer opens
both, and `worldscan view` prefers the small one. It is drawn while it loads: the most
important Gaussians come first. An NVIDIA GPU makes this much faster but is not required.
The format is described in [docs/wsplat.md](docs/wsplat.md).

## Licence

[Apache-2.0](LICENSE)
