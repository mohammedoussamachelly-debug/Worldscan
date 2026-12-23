"""Pinhole cameras, in the OpenCV/COLMAP convention.

x points right, y down, z forward. The centre of the top-left pixel is (0.5, 0.5).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import Tensor


@dataclass(frozen=True)
class Camera:
    world_to_camera: Tensor  # [4, 4]
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    name: str = ""

    @property
    def intrinsics(self) -> Tensor:
        return torch.tensor(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            device=self.world_to_camera.device,
            dtype=self.world_to_camera.dtype,
        )

    @property
    def centre(self) -> Tensor:
        """Position of the camera in world space."""
        rotation, translation = self.world_to_camera[:3, :3], self.world_to_camera[:3, 3]
        return -rotation.T @ translation

    def resized(self, max_side: int) -> Camera:
        """The same view with fewer pixels. Never enlarges."""
        scale = min(1.0, max_side / max(self.width, self.height))
        width, height = round(self.width * scale), round(self.height * scale)
        sx, sy = width / self.width, height / self.height
        return replace(
            self, fx=self.fx * sx, fy=self.fy * sy, cx=self.cx * sx, cy=self.cy * sy,
            width=width, height=height,
        )  # fmt: skip

    def to(self, device: torch.device | str) -> Camera:
        return replace(self, world_to_camera=self.world_to_camera.to(device))


def look_at(eye: Tensor, target: Tensor, up: Tensor) -> Tensor:
    """World-to-camera matrix of a camera at ``eye`` that looks at ``target``."""
    forward = torch.nn.functional.normalize(target - eye, dim=0)
    right = torch.linalg.cross(forward, up)
    if right.norm() < 1e-6:
        raise ValueError("the viewing direction and the up vector are parallel")
    right = torch.nn.functional.normalize(right, dim=0)
    rotation = torch.stack([right, torch.linalg.cross(forward, right), forward])
    matrix = torch.eye(4, dtype=eye.dtype, device=eye.device)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = -rotation @ eye
    return matrix
