# WorldScan

Film a room with a phone, turn it into a 3D Gaussian Splatting scene, walk
through it in the browser, and search it with text ("red chair").

> **Status: early development.** Reconstruction works on a public benchmark scene
> and on two videos: a sample phone video and a low-resolution video of a room
> ([measured results](benchmarks/README.md)). The browser viewer draws a
> room of one million Gaussians in about 11 ms per frame on a laptop RTX 4050.

## Roadmap

| Stage | Goal | Status |
|---|---|---|
| 1 | Phone video to 3D scene (COLMAP, gsplat) | In progress |
| 2 | WebGPU viewer written from scratch | In progress |
| 3 | Text search (SAM 2, OpenCLIP) | Not started |
| 4 | Scene compression and streaming | Not started |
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

## Licence

[Apache-2.0](LICENSE)
