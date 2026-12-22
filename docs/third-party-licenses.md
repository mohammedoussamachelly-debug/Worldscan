# Third-party licences

WorldScan is released under [Apache-2.0](../LICENSE). This file lists what it
relies on. An entry is added in the same pull request as the dependency.

| Component | Version | Licence | How it is used |
|---|---|---|---|
| [gsplat](https://github.com/nerfstudio-project/gsplat) | 1.5.3 | Apache-2.0 | Gaussian rasteriser. Compiled on Colab with one build flag changed (`-std=c++17` to `-std=c++20`) when PyTorch requires it |
| [GLM](https://github.com/g-truc/glm) | bundled with gsplat | MIT or Happy Bunny | Compiled into gsplat |
| [PyTorch](https://github.com/pytorch/pytorch) | provided by Colab | BSD-3-Clause | Tensors and gradients |

## Deliberately not used

| Component | Reason |
|---|---|
| Original Inria 3DGS code | Licence limited to research and evaluation |
| `plyfile` | GPL. WorldScan will have its own small `.ply` reader and writer |
