"""A small room made of Gaussians, for tests and for development without a GPU.

The same seed always gives the same scene. Objects have known names, colours and
positions, so later stages can use it to test text search as well.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from worldscan import sh
from worldscan.cameras import Camera, look_at
from worldscan.gaussians import Gaussians

ROOM_HALF_SIZE = 2.0  # metres
ROOM_HEIGHT = 2.4
UP = (0.0, -1.0, 0.0)  # y points down, as in the cameras: the floor is at y = 0


@dataclass(frozen=True)
class Box:
    name: str
    centre: tuple[float, float, float]
    size: tuple[float, float, float]
    colour: tuple[float, float, float]


OBJECTS = (
    Box("red chair", (-0.8, -0.35, 0.5), (0.5, 0.7, 0.5), (0.80, 0.12, 0.10)),
    Box("blue table", (0.7, -0.30, 0.6), (0.9, 0.6, 0.6), (0.12, 0.25, 0.75)),
    Box("green plant", (0.2, -0.45, -0.9), (0.3, 0.9, 0.3), (0.12, 0.60, 0.20)),
)


@dataclass(frozen=True)
class SyntheticScene:
    gaussians: Gaussians
    labels: Tensor  # [N] index in OBJECTS, or -1 for the floor and the walls
    cameras: list[Camera]


def _box_surface(box: Box, count: int, rng: torch.Generator) -> Tensor:
    size, centre = torch.tensor(box.size), torch.tensor(box.centre)
    areas = torch.stack([size[1] * size[2], size[0] * size[2], size[0] * size[1]])
    axis = torch.multinomial(areas, count, replacement=True, generator=rng)
    points = torch.rand(count, 3, generator=rng) - 0.5
    side = torch.randint(0, 2, (count,), generator=rng).float() - 0.5
    points[torch.arange(count), axis] = side
    return points * size + centre


def _shell(count: int, rng: torch.Generator) -> tuple[Tensor, Tensor]:
    """Floor and four walls, with a checker pattern that gives them texture."""
    face = torch.randint(0, 5, (count,), generator=rng)
    u = (torch.rand(count, generator=rng) * 2 - 1) * ROOM_HALF_SIZE
    v = torch.rand(count, generator=rng)
    fixed = torch.full_like(u, ROOM_HALF_SIZE)
    height = -v * ROOM_HEIGHT
    floor_z = (v * 2 - 1) * ROOM_HALF_SIZE
    faces = torch.stack(
        [
            torch.stack([u, torch.zeros_like(u), floor_z], -1),
            torch.stack([u, height, fixed], -1),
            torch.stack([u, height, -fixed], -1),
            torch.stack([fixed, height, u], -1),
            torch.stack([-fixed, height, u], -1),
        ]
    )
    points = faces[face, torch.arange(count)]
    checker = (torch.floor(points * 1.25 + 1e-4).sum(-1) % 2)[:, None]
    base = torch.where((face == 0)[:, None], torch.tensor([0.50, 0.36, 0.24]), torch.tensor(0.72))
    return points, base * (0.75 + 0.25 * checker)


def orbit_cameras(count: int, width: int, height: int, fov_degrees: float = 70.0) -> list[Camera]:
    """Cameras inside the room that turn around its centre at two heights."""
    focal = 0.5 * width / math.tan(math.radians(fov_degrees) / 2)
    cameras = []
    for i in range(count):
        angle = 2 * math.pi * i / count
        eye = torch.tensor([1.6 * math.cos(angle), -1.2 - 0.4 * (i % 2), 1.6 * math.sin(angle)])
        pose = look_at(eye, torch.tensor([0.0, -0.5, 0.0]), torch.tensor(UP))
        cameras.append(
            Camera(pose, focal, focal, width / 2, height / 2, width, height, f"frame_{i:04d}.png")
        )
    return cameras


def make_scene(
    count: int = 1200, views: int = 24, width: int = 64, height: int = 48, seed: int = 0
) -> SyntheticScene:
    rng = torch.Generator().manual_seed(seed)
    per_object = count // 8
    points, colours, labels = [], [], []
    for index, box in enumerate(OBJECTS):
        points.append(_box_surface(box, per_object, rng))
        colours.append(torch.tensor(box.colour).expand(per_object, 3))
        labels.append(torch.full((per_object,), index))
    shell_count = count - per_object * len(OBJECTS)
    shell_points, shell_colours = _shell(shell_count, rng)
    points.append(shell_points)
    colours.append(shell_colours)
    labels.append(torch.full((shell_count,), -1))

    means, label = torch.cat(points), torch.cat(labels)
    rgb = (torch.cat(colours) + 0.05 * torch.randn(count, 3, generator=rng)).clamp(0.02, 0.98)
    spacing = torch.where(label >= 0, 0.055, 0.15) * math.sqrt(1200 / count)
    log_scales = spacing.log()[:, None] + 0.15 * torch.randn(count, 3, generator=rng)
    coefficients = torch.zeros(count, 4, 3)
    coefficients[:, 0] = sh.from_rgb(rgb)
    coefficients[:, 1:] = 0.03 * torch.randn(count, 3, 3, generator=rng)
    gaussians = Gaussians(
        means=means,
        quats=torch.nn.functional.normalize(torch.randn(count, 4, generator=rng), dim=-1),
        log_scales=log_scales,
        logit_opacities=torch.full((count,), 2.5),
        sh=coefficients,
    )
    return SyntheticScene(gaussians, label, orbit_cameras(views, width, height))
