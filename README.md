# WorldScan

Film a room with a phone, turn it into a 3D Gaussian Splatting scene, walk
through it in the browser, and search it with text ("red chair").

> **Status: early development.** Reconstruction works on a public benchmark scene
> ([measured results](benchmarks/README.md)). It has not been tried on a real phone
> video yet, and there is no viewer.

## Roadmap

| Stage | Goal | Status |
|---|---|---|
| 1 | Phone video to 3D scene (COLMAP, gsplat) | In progress |
| 2 | WebGPU viewer written from scratch | Not started |
| 3 | Text search (SAM 2, OpenCLIP) | Not started |
| 4 | Scene compression and streaming | Not started |
| 5 | Web app, demo and documentation | Not started |

## Licence

[Apache-2.0](LICENSE)
