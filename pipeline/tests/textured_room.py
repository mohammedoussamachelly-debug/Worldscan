"""Images of a textured room with known cameras, made by ray casting.

Detailed enough for COLMAP to work on, unlike the small Gaussian test scene.
"""

import math

import cv2
import numpy as np
import torch

from worldscan.cameras import Camera, look_at

BOXES = [  # (lowest corner, highest corner); the first one is the room itself
    ((-2.0, -2.4, -2.0), (2.0, 0.0, 2.0)),
    ((-0.5, -0.8, -0.4), (0.4, 0.0, 0.5)),
    ((0.7, -1.2, 0.6), (1.2, 0.0, 1.1)),
]
SIZE = 512


def _textures(count: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    out = np.zeros((count, SIZE, SIZE, 3), np.float32)
    for texture in out:
        for cells, weight in ((8, 0.4), (32, 0.35), (128, 0.25)):
            noise = rng.random((cells, cells, 3), np.float32)
            texture += weight * cv2.resize(noise, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    return (out - 0.5) * 1.8 + 0.5


TEXTURES = _textures(6 * len(BOXES))


def cameras(count: int, width: int = 640, height: int = 480) -> list[Camera]:
    result = []
    for i in range(count):
        angle = math.radians(200 * i / (count - 1))
        eye = torch.tensor([1.35 * math.cos(angle), -1.4 + 0.15 * math.sin(5 * angle),
                            1.35 * math.sin(angle)], dtype=torch.float64)  # fmt: skip
        target = torch.tensor([0.0, -0.7, 0.0], dtype=torch.float64)
        pose = look_at(eye, target, torch.tensor([0.0, -1.0, 0.0], dtype=torch.float64))
        name = f"frame_{i:04d}.jpg"
        result.append(Camera(pose, 460, 460, width / 2, height / 2, width, height, name))
    return result


def draw(camera: Camera) -> np.ndarray:
    """RGB uint8 image."""
    pose = camera.world_to_camera.numpy()
    x = (np.arange(camera.width) + 0.5 - camera.cx) / camera.fx
    y = (np.arange(camera.height) + 0.5 - camera.cy) / camera.fy
    grid = np.stack([*np.meshgrid(x, y), np.ones((camera.height, camera.width))], -1)
    rays = grid.reshape(-1, 3) @ pose[:3, :3]
    eye = camera.centre.numpy()
    nearest = np.full(len(rays), np.inf)
    colour = np.zeros((len(rays), 3), np.float32)
    for index, (low, high) in enumerate(BOXES):
        with np.errstate(divide="ignore", invalid="ignore"):
            t0, t1 = (np.array(low) - eye) / rays, (np.array(high) - eye) / rays
        first, last = np.minimum(t0, t1), np.maximum(t0, t1)
        inside = index == 0  # seen from inside, so the far side is visible
        hit = last.min(1) if inside else first.max(1)
        axis = last.argmin(1) if inside else first.argmax(1)
        valid = (hit > 0) & (hit < nearest) & (inside | (first.max(1) < last.min(1)))
        points = eye + rays * np.where(valid, hit, 0)[:, None]
        rows = np.arange(len(rays))
        side = points[rows, axis] > (np.array(low) + np.array(high))[axis] / 2
        uv = points[rows[:, None], np.stack([(axis + 1) % 3, (axis + 2) % 3], 1)]
        pixel = np.floor(uv * 128).astype(int) % SIZE
        sample = TEXTURES[index * 6 + axis * 2 + side, pixel[:, 0], pixel[:, 1]]
        colour[valid], nearest[valid] = sample[valid], hit[valid]
    image = colour.reshape(camera.height, camera.width, 3)
    return (image.clip(0, 1) * 255).astype(np.uint8)
