from __future__ import annotations

from typing import NamedTuple, Protocol

from torch import Tensor

from worldscan.cameras import Camera
from worldscan.gaussians import Gaussians


class RenderOutput(NamedTuple):
    rgb: Tensor  # [H, W, 3]
    alpha: Tensor  # [H, W]


class Renderer(Protocol):
    def __call__(
        self, gaussians: Gaussians, camera: Camera, background: Tensor | None = None
    ) -> RenderOutput: ...
