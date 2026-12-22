"""Image quality measures. Images are [H, W, 3] tensors with values in 0..1."""

from __future__ import annotations

from functools import cache

import torch
import torch.nn.functional as F
from torch import Tensor


def psnr(image: Tensor, target: Tensor) -> float:
    """Peak signal-to-noise ratio in dB. Higher is better."""
    return -10 * torch.log10(F.mse_loss(image, target)).item()


def ssim(image: Tensor, target: Tensor) -> Tensor:
    """Structural similarity (Wang et al. 2004), 11-pixel Gaussian window. 1 is identical."""
    offsets = torch.arange(11, device=image.device, dtype=image.dtype) - 5
    window = torch.exp(-(offsets**2) / (2 * 1.5**2))
    window = window / window.sum()

    def blur(x: Tensor) -> Tensor:
        x = F.conv2d(x, window.view(1, 1, -1, 1), padding=(5, 0))
        return F.conv2d(x, window.view(1, 1, 1, -1), padding=(0, 5))

    a, b = (x.permute(2, 0, 1)[:, None] for x in (image, target))
    mean_a, mean_b = blur(a), blur(b)
    var_a = blur(a * a) - mean_a**2
    var_b = blur(b * b) - mean_b**2
    covariance = blur(a * b) - mean_a * mean_b
    c1, c2 = 0.01**2, 0.03**2
    score = (2 * mean_a * mean_b + c1) * (2 * covariance + c2)
    return (score / ((mean_a**2 + mean_b**2 + c1) * (var_a + var_b + c2))).mean()


@cache
def _lpips_network(device: str):
    import lpips

    return lpips.LPIPS(net="vgg", verbose=False).to(device).eval()


@torch.no_grad()
def lpips_vgg(image: Tensor, target: Tensor) -> float:
    """Perceptual distance (Zhang et al. 2018), VGG version. Lower is better."""
    a, b = (x.permute(2, 0, 1)[None] for x in (image, target))
    return _lpips_network(str(image.device))(a, b, normalize=True).item()
