# Third-party licences

WorldScan is released under [Apache-2.0](../LICENSE). This file lists what it
relies on. An entry is added in the same pull request as the dependency.

| Component | Version | Licence | How it is used |
|---|---|---|---|
| [gsplat](https://github.com/nerfstudio-project/gsplat) | 1.5.3 | Apache-2.0 | Gaussian rasteriser. Compiled on Colab with one build flag changed (`-std=c++17` to `-std=c++20`) when PyTorch requires it |
| [GLM](https://github.com/g-truc/glm) | bundled with gsplat | MIT or Happy Bunny | Compiled into gsplat |
| [PyTorch](https://github.com/pytorch/pytorch) | provided by Colab | BSD-3-Clause | Tensors and gradients |
| [torchvision](https://github.com/pytorch/vision) | 0.29.1 | BSD-3-Clause | Needed by LPIPS |
| [NumPy](https://github.com/numpy/numpy), [SciPy](https://github.com/scipy/scipy) | 2.x, 1.x | BSD-3-Clause | Arrays, nearest-neighbour search |
| [OpenCV](https://github.com/opencv/opencv-python) (headless) | 5.1 | Apache-2.0 | Reading images, sharpness, tracking. Its wheels bundle FFmpeg under LGPL-2.1 |
| [COLMAP / pycolmap](https://github.com/colmap/colmap) | 4.2.1 | BSD-3-Clause | Camera estimation |
| [LPIPS](https://github.com/richzhang/PerceptualSimilarity) | 0.1.4 | BSD-2-Clause | Quality metric. Downloads torchvision's VGG-16 weights when used |
| [SAM 2.1](https://github.com/facebookresearch/sam2) small, weights | `facebook/sam2.1-hiera-small` | Apache-2.0 | Cuts images into regions. Downloaded when used |
| [CLIP ViT-B/16, LAION-2B](https://huggingface.co/laion/CLIP-ViT-B-16-laion2B-s34B-b88K), weights | revision `7288da5` | MIT | Compares regions with texts. Downloaded when used |
| [Transformers](https://github.com/huggingface/transformers) | 5.27.1 | Apache-2.0 | Runs SAM 2 |
| [OpenCLIP](https://github.com/mlfoundations/open_clip) | 4.3.0 | MIT-style | Runs CLIP |
| [FastAPI](https://github.com/fastapi/fastapi), [Uvicorn](https://github.com/encode/uvicorn) | 0.168.4, 0.58.0 | MIT, BSD-3-Clause | Local server and web site |
| [Typer](https://github.com/fastapi/typer) | 0.15 or later | MIT | Command line |
| [FFmpeg](https://ffmpeg.org) | installed by the user, or by the Dockerfile from Debian | LGPL or GPL, depending on the build | Run as a separate program, never linked. The repository does not contain it, but an image built with the Dockerfile does (GPL build): keep that in mind before sharing an image |
| [Python](https://hub.docker.com/_/python) and [Node](https://hub.docker.com/_/node) images, Debian | 3.13, 24 | PSF, MIT, various | Base of the Docker image. Node only builds the viewer |
| pytest, Ruff, HTTPX | 9.2.0, 0.17.8, 0.29.0 | MIT, MIT, BSD-3-Clause | Development only |
| TypeScript, Playwright | 7.1.2, 1.66.1 | Apache-2.0 | Development only. The viewer itself has no runtime dependency |
| Vite, Vitest, @types/node | 8.4.5, 5.1.2, 26.6.12 | MIT | Development only |
| @webgpu/types | 0.1.74 | BSD-3-Clause | Development only |

## Data

| Dataset | Terms | How it is used |
|---|---|---|
| [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) | No licence stated on the project page | Metrics only. Images and scenes made from them are never redistributed |
| Zip-NeRF scene `berlin`, from [Google Research](https://smerf-3d.github.io) (Barron et al. 2023; Duckworth et al. 2024) | CC BY 4.0 | 293 photos of one room, for the public demo and `docs/demo.webp`. The credit must stay visible wherever the scene is shown. Changed: turned into Gaussians |

## Deliberately not used

| Component | Reason |
|---|---|
| Original Inria 3DGS code | Licence limited to research and evaluation |
| `sam2` on PyPI | Not published by Meta. The weights are loaded with Transformers instead |
| `plyfile` | GPL. WorldScan will have its own small `.ply` reader and writer |
