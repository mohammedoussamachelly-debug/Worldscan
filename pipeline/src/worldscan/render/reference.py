"""A slow, simple, differentiable renderer that runs without a GPU.

Written from the equations of Kerbl et al. 2023 (3D Gaussian Splatting) and
Zwicker et al. 2001 (EWA splatting). It exists for tests, for development on the
synthetic scene, and as the reference that the WebGPU viewer is compared with.

The constants below reproduce choices made by gsplat, so that both renderers give
the same image.
"""

from __future__ import annotations

import torch
from torch import Tensor

from worldscan import sh
from worldscan.cameras import Camera
from worldscan.gaussians import Gaussians, quats_to_rotations
from worldscan.render.base import RenderOutput

PIXEL_BLUR = 0.3  # added to the 2D variances, so no Gaussian is thinner than a pixel
MIN_ALPHA = 1 / 255  # contributions below one 8-bit step are skipped
NEAR = 0.01
EDGE_MARGIN = 0.3  # see _limited_slopes
_PIXELS_PER_CHUNK = 8192


def _limited_slopes(slope: Tensor, focal: float, centre: float, size: int) -> Tensor:
    """Limit x/z (or y/z) to slightly outside the image.

    The Jacobian grows without bound for a Gaussian beside the camera. Without this
    limit, such a Gaussian would be smeared over the whole image.
    """
    margin = EDGE_MARGIN * 0.5 * size / focal
    return slope.clamp(-centre / focal - margin, (size - centre) / focal + margin)


def project(gaussians: Gaussians, camera: Camera) -> tuple[Tensor, Tensor, Tensor]:
    """Project to the image. Returns 2D centres [N, 2], covariances [N, 2, 2], depths [N]."""
    rotation = camera.world_to_camera[:3, :3]
    points = gaussians.means @ rotation.T + camera.world_to_camera[:3, 3]
    x, y, z = points.unbind(-1)
    centres = torch.stack([camera.fx * x / z + camera.cx, camera.fy * y / z + camera.cy], dim=-1)

    # Covariance in camera space is M M^T, with M = R_camera R_gaussian diag(scales).
    m = rotation @ quats_to_rotations(gaussians.quats) * gaussians.scales[:, None, :]
    # The projection is not linear, so use its first-order approximation (Jacobian).
    slope_x = _limited_slopes(x / z, camera.fx, camera.cx, camera.width)
    slope_y = _limited_slopes(y / z, camera.fy, camera.cy, camera.height)
    fx_z, fy_z, zero = camera.fx / z, camera.fy / z, torch.zeros_like(z)
    jacobian = torch.stack(
        [fx_z, zero, -fx_z * slope_x, zero, fy_z, -fy_z * slope_y], dim=-1
    ).reshape(-1, 2, 3)
    jm = jacobian @ m
    blur = PIXEL_BLUR * torch.eye(2, dtype=z.dtype, device=z.device)
    return centres, jm @ jm.transpose(1, 2) + blur, z


def render_reference(
    gaussians: Gaussians, camera: Camera, background: Tensor | None = None
) -> RenderOutput:
    rotation, translation = camera.world_to_camera[:3, :3], camera.world_to_camera[:3, 3]
    depth = (gaussians.means @ rotation.T + translation)[:, 2].detach()
    order = depth.argsort()  # front to back
    order = order[depth[order] > NEAR]
    visible = gaussians.map(lambda t: t[order])

    centres, covariances, _ = project(visible, camera)
    inverse = torch.linalg.inv(covariances)
    directions = torch.nn.functional.normalize(visible.means - camera.centre, dim=-1)
    colours = sh.to_rgb(visible.sh, directions)

    device, dtype = centres.device, centres.dtype
    rows = torch.arange(camera.height, device=device, dtype=dtype) + 0.5
    cols = torch.arange(camera.width, device=device, dtype=dtype) + 0.5
    grid_y, grid_x = torch.meshgrid(rows, cols, indexing="ij")
    pixels = torch.stack([grid_x, grid_y], dim=-1).reshape(-1, 2)

    rgb_chunks, alpha_chunks = [], []
    for chunk in pixels.split(_PIXELS_PER_CHUNK):
        offset = chunk[:, None] - centres[None]  # [P, N, 2]
        distance = (
            inverse[:, 0, 0] * offset[..., 0] ** 2
            + 2 * inverse[:, 0, 1] * offset[..., 0] * offset[..., 1]
            + inverse[:, 1, 1] * offset[..., 1] ** 2
        )
        alpha = visible.opacities * torch.exp(-0.5 * distance)
        alpha = torch.where(alpha < MIN_ALPHA, 0.0, alpha)
        # Light that still passes after each Gaussian, shifted by one: a Gaussian
        # is dimmed by those in front of it, not by itself.
        through = torch.cumprod(1 - alpha, dim=1)
        before = torch.cat([torch.ones_like(through[:, :1]), through[:, :-1]], dim=1)
        weights = alpha * before
        rgb_chunks.append(weights @ colours)
        alpha_chunks.append(weights.sum(dim=1))

    shape = (camera.height, camera.width)
    rgb = torch.cat(rgb_chunks).reshape(*shape, 3)
    alpha = torch.cat(alpha_chunks).reshape(shape)
    if background is not None:
        rgb = rgb + (1 - alpha)[..., None] * background
    return RenderOutput(rgb, alpha)
