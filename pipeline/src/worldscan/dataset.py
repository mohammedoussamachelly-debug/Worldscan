"""The training input: undistorted images, their cameras, and a sparse point cloud.

It is stored in plain files, so training does not need COLMAP to be installed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import Tensor

from worldscan.cameras import Camera
from worldscan.errors import WorldScanError
from worldscan.scene_folder import write_json

TEST_EVERY = 8


@dataclass(frozen=True)
class Dataset:
    cameras: list[Camera]
    images: list[Tensor]  # uint8 [H, W, 3], RGB
    points: Tensor  # [P, 3]
    colours: Tensor  # [P, 3] in 0..1

    @property
    def test_indices(self) -> list[int]:
        """Every 8th image, never used for training."""
        return list(range(0, len(self.cameras), TEST_EVERY))

    @property
    def train_indices(self) -> list[int]:
        return [i for i in range(len(self.cameras)) if i % TEST_EVERY != 0]

    @property
    def extent(self) -> float:
        """Radius of the camera positions. Learning rates scale with it."""
        centres = torch.stack([c.centre for c in self.cameras])
        return 1.1 * (centres - centres.mean(0)).norm(dim=1).max().item()


def save_cameras(folder: Path, cameras: list[Camera], points: Tensor, colours: Tensor) -> None:
    np.save(folder / "points.npy", torch.cat([points, colours], dim=1).numpy().astype(np.float32))
    write_json(
        folder / "cameras.json",
        [
            {
                "name": c.name, "width": c.width, "height": c.height,
                "fx": c.fx, "fy": c.fy, "cx": c.cx, "cy": c.cy,
                "world_to_camera": c.world_to_camera.tolist(),
            }
            for c in cameras
        ],
    )  # fmt: skip


def save(folder: Path, dataset: Dataset) -> None:
    (folder / "images").mkdir(parents=True, exist_ok=True)
    for camera, image in zip(dataset.cameras, dataset.images, strict=True):
        cv2.imwrite(str(folder / "images" / camera.name), image.numpy()[..., ::-1])
    save_cameras(folder, dataset.cameras, dataset.points, dataset.colours)


def read_cameras(folder: Path) -> list[Camera]:
    """The cameras in the order of the file."""
    path = folder / "cameras.json"
    if not path.exists():
        raise WorldScanError(f"{path} is missing. Run `worldscan poses` first.")
    cameras = []
    for entry in json.loads(path.read_text(encoding="utf-8")):
        if Path(entry["name"]).name != entry["name"]:
            raise WorldScanError(f"Unsafe image name in cameras.json: {entry['name']}")
        matrix = torch.tensor(entry.pop("world_to_camera"), dtype=torch.float32)
        cameras.append(Camera(world_to_camera=matrix, **entry))
    return cameras


def load(folder: Path) -> Dataset:
    cameras, images = sorted(read_cameras(folder), key=lambda c: c.name), []
    for camera in cameras:
        image = cv2.imread(str(folder / "images" / camera.name), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (camera.height, camera.width):
            raise WorldScanError(f"Image {camera.name} is missing or has the wrong size.")
        images.append(torch.from_numpy(image[..., ::-1].copy()))
    table = torch.from_numpy(np.load(folder / "points.npy", allow_pickle=False))
    return Dataset(cameras, images, table[:, :3], table[:, 3:])
