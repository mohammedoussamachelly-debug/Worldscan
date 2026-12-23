"""The fast renderer used for real training. It needs an NVIDIA GPU."""

from __future__ import annotations

import torch
from torch import Tensor

from worldscan.cameras import Camera
from worldscan.errors import WorldScanError
from worldscan.gaussians import Gaussians
from worldscan.render.base import RenderOutput


def gsplat_available() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        import gsplat  # noqa: F401
    except ImportError:
        return False
    return True


def render_gsplat(
    gaussians: Gaussians, camera: Camera, background: Tensor | None = None
) -> RenderOutput:
    try:
        from gsplat import rasterization
    except ImportError as error:
        raise WorldScanError("gsplat is not installed. Use notebooks/ on Colab.") from error
    rgb, alpha, _ = rasterization(
        means=gaussians.means,
        quats=gaussians.quats,
        scales=gaussians.scales,
        opacities=gaussians.opacities,
        colors=gaussians.sh,
        viewmats=camera.world_to_camera[None],
        Ks=camera.intrinsics[None],
        width=camera.width,
        height=camera.height,
        sh_degree=gaussians.sh_degree,
        backgrounds=None if background is None else background[None],
    )
    return RenderOutput(rgb[0], alpha[0, ..., 0])
