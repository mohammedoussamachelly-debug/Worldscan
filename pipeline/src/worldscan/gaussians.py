"""The scene representation: a set of 3D Gaussians.

Values are stored the way they are trained and the way .ply files hold them:
scales as logarithms and opacities as logits, so that any real number is valid.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch
from torch import Tensor


@dataclass
class Gaussians:
    means: Tensor  # [N, 3] centres in world space
    quats: Tensor  # [N, 4] rotations as (w, x, y, z), not necessarily normalised
    log_scales: Tensor  # [N, 3]
    logit_opacities: Tensor  # [N]
    sh: Tensor  # [N, (degree + 1)^2, 3] spherical harmonic coefficients

    def __post_init__(self) -> None:
        n = len(self.means)
        expected = {
            "means": (n, 3),
            "quats": (n, 4),
            "log_scales": (n, 3),
            "logit_opacities": (n,),
        }
        for name, shape in expected.items():
            if tuple(getattr(self, name).shape) != shape:
                raise ValueError(
                    f"{name} has shape {tuple(getattr(self, name).shape)}, not {shape}"
                )
        if self.sh.ndim != 3 or len(self.sh) != n or self.sh.shape[2] != 3:
            raise ValueError(f"sh has shape {tuple(self.sh.shape)}, not ({n}, K, 3)")
        if self.sh.shape[1] not in (1, 4, 9, 16):
            raise ValueError(f"sh has {self.sh.shape[1]} coefficients, expected 1, 4, 9 or 16")

    def __len__(self) -> int:
        return len(self.means)

    @property
    def sh_degree(self) -> int:
        return {1: 0, 4: 1, 9: 2, 16: 3}[self.sh.shape[1]]

    @property
    def scales(self) -> Tensor:
        return self.log_scales.exp()

    @property
    def opacities(self) -> Tensor:
        return self.logit_opacities.sigmoid()

    def map(self, fn) -> Gaussians:
        """Apply a function, such as ``lambda t: t.cpu()``, to every tensor."""
        return Gaussians(**{f.name: fn(getattr(self, f.name)) for f in fields(self)})


def quats_to_rotations(quats: Tensor) -> Tensor:
    """Convert (w, x, y, z) quaternions [N, 4] to rotation matrices [N, 3, 3]."""
    w, x, y, z = torch.nn.functional.normalize(quats, dim=-1).unbind(-1)
    rows = [
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ]  # fmt: skip
    return torch.stack(rows, dim=-1).reshape(-1, 3, 3)
