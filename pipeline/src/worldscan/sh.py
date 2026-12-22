"""Spherical harmonics: colour that changes with the viewing direction.

The basis is the real, orthonormal one, with the sign and ordering convention
that 3D Gaussian Splatting .ply files use.
"""

from __future__ import annotations

import torch
from torch import Tensor

C0 = 0.28209479177387814  # value of the constant (degree 0) function


def basis(directions: Tensor, degree: int) -> Tensor:
    """Evaluate the basis for unit directions [..., 3]. Returns [..., (degree + 1)^2]."""
    if not 0 <= degree <= 3:
        raise ValueError(f"degree must be between 0 and 3, got {degree}")
    x, y, z = directions.unbind(-1)
    out = [torch.full_like(x, C0)]
    if degree >= 1:
        c = 0.4886025119029199
        out += [-c * y, c * z, -c * x]
    if degree >= 2:
        c = 1.0925484305920792
        out += [
            c * x * y,
            -c * y * z,
            0.31539156525252005 * (3 * z * z - 1),
            -c * x * z,
            0.5462742152960396 * (x * x - y * y),
        ]
    if degree >= 3:
        out += [
            -0.5900435899266435 * y * (3 * x * x - y * y),
            2.890611442640554 * x * y * z,
            -0.4570457994644658 * y * (5 * z * z - 1),
            0.3731763325901154 * z * (5 * z * z - 3),
            -0.4570457994644658 * x * (5 * z * z - 1),
            1.445305721320277 * z * (x * x - y * y),
            -0.5900435899266435 * x * (x * x - 3 * y * y),
        ]
    return torch.stack(out, dim=-1)


def to_rgb(sh: Tensor, directions: Tensor) -> Tensor:
    """Colour of each Gaussian. sh: [N, K, 3], directions: [N, 3]. Returns [N, 3]."""
    degree = {1: 0, 4: 1, 9: 2, 16: 3}[sh.shape[1]]
    return ((basis(directions, degree)[..., None] * sh).sum(dim=1) + 0.5).clamp_min(0.0)


def from_rgb(rgb: Tensor) -> Tensor:
    """Degree 0 coefficients that reproduce a constant colour."""
    return (rgb - 0.5) / C0
