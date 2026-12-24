"""Make a scene searchable: give every Gaussian a feature that can be compared with text.

SAM 2 cuts each training image into regions, OpenCLIP describes each region with 512
numbers, and these are compressed to a few numbers and lifted to the Gaussians.
"""

from __future__ import annotations

import os
import time
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from worldscan import dataset as datasets
from worldscan import regions as models
from worldscan.errors import WorldScanError
from worldscan.lift import View, lift
from worldscan.ply import read_ply
from worldscan.scene_folder import SceneFolder
from worldscan.train import hardware, shrink_dataset


@dataclass(frozen=True)
class IndexSettings:
    method: str = "regions"  # "regions" uses SAM 2; "patches" is the baseline without it
    dimensions: int = 64
    max_images: int = 100
    max_side: int = 756  # of the images that the models see
    lift_side: int = 378  # lifting is 4 times faster at half size, and as good


@dataclass(frozen=True)
class Index:
    features: Tensor  # [N, K] unit vectors, or 0 for a Gaussian that no image shows
    basis: Tensor  # [512, K] a text vector times this matrix can be compared with them
    best_camera: Tensor  # [N] place in cameras.json of the camera that shows it most


def compress(features: Tensor, dimensions: int) -> Tensor:
    """Orthonormal basis [D, K] that keeps as much as possible of the features (SVD).

    The mean is not removed, so that dot products with a text keep their meaning.
    """
    _, vectors = torch.linalg.eigh(features.double().T @ features.double())
    return vectors.flip(1)[:, :dimensions].to(features.dtype)


def resize_regions(regions: Tensor, height: int, width: int) -> Tensor:
    """Take the region at the centre of each new pixel."""
    rows = ((torch.arange(height) + 0.5) * regions.shape[0] / height).long()
    columns = ((torch.arange(width) + 0.5) * regions.shape[1] / width).long()
    return regions[rows][:, columns]


def save(path: Path, index: Index) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as file:
        np.savez(
            file,
            features=index.features.cpu().numpy().astype(np.float16),
            basis=index.basis.cpu().numpy(),
            best_camera=index.best_camera.cpu().numpy().astype(np.uint16),
        )
    os.replace(temporary, path)


def load(path: Path) -> Index:
    with np.load(path, allow_pickle=False) as file:
        return Index(
            features=torch.from_numpy(file["features"]).float(),
            basis=torch.from_numpy(file["basis"]).float(),
            best_camera=torch.from_numpy(file["best_camera"].astype(np.int64)),
        )


def load_untrusted(path: Path, gaussians: int, cameras: int) -> Index:
    """Read an index that someone sent, and check that it belongs to this scene."""
    try:
        with zipfile.ZipFile(path) as archive:
            if any(part.compress_type != zipfile.ZIP_STORED for part in archive.infolist()):
                raise WorldScanError("the search index is compressed")  # could unpack to anything
        index = load(path)
    except (KeyError, ValueError, TypeError, OSError, EOFError, MemoryError, zipfile.BadZipFile):
        raise WorldScanError("the search index is damaged") from None
    features, basis, best = index.features, index.basis, index.best_camera
    if features.ndim != 2 or basis.ndim != 2 or best.ndim != 1:
        raise WorldScanError("the search index is damaged")
    if len(features) != gaussians or len(best) != gaussians:
        raise WorldScanError("the search index was made for another scene.ply")
    if gaussians and not 0 <= int(best.min()) <= int(best.max()) < cameras:
        raise WorldScanError("the search index was made for another video")
    if features.shape[1] != basis.shape[1] or not (
        torch.isfinite(features).all() and torch.isfinite(basis).all()
    ):
        raise WorldScanError("the search index is damaged")
    return index


def describe(
    data: datasets.Dataset, settings: IndexSettings, device: str, log=print
) -> list[tuple[int, Tensor, Tensor]]:
    """For some training images: its index, its regions [H, W], their features [R, 512]."""
    if settings.method not in ("regions", "patches"):
        raise WorldScanError(f"Unknown method {settings.method}. Choose: regions, patches.")
    clip = models.Clip(device)
    segment = models.Segmenter(device) if settings.method == "regions" else None
    train = data.train_indices
    count = min(settings.max_images, len(train))
    chosen = [train[i] for i in np.linspace(0, len(train) - 1, count).round().astype(int)]
    found = []
    for done, i in enumerate(chosen, start=1):
        image = data.images[i]
        if segment is None:
            regions, features = clip.patches(image)
        else:
            masks = segment(image)
            regions, features = models.flatten(masks), clip.regions(image, masks)
        found.append((i, regions.cpu(), features.cpu()))
        if done % 20 == 0 or done == count:
            log(f"described {done}/{count} images")
    return found


def run(scene: SceneFolder, settings: IndexSettings | None = None, *, log=print) -> dict:
    settings = settings or IndexSettings()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gaussians = read_ply(scene.require(scene.ply, "train")).map(lambda t: t.to(device))
    data = shrink_dataset(datasets.load(scene.dataset), settings.max_side)
    start = time.perf_counter()
    found = describe(data, settings, device, log)
    described = time.perf_counter()

    everything = torch.cat([features for _, _, features in found]).to(device)
    if not len(everything):
        raise WorldScanError("SAM 2 found no region in any image. Are the images blank?")
    basis = compress(everything, settings.dimensions)
    kept = ((everything @ basis).square().sum() / everything.square().sum()).item()
    views = (
        View(
            camera := data.cameras[i].resized(settings.lift_side).to(device),
            resize_regions(regions, camera.height, camera.width).to(device),
            features.to(device) @ basis,
        )
        for i, regions, features in found
    )
    lifted, weights, best_view = lift(gaussians, views)
    order = {c.name: k for k, c in enumerate(datasets.read_cameras(scene.dataset))}
    numbers = torch.tensor([order[data.cameras[i].name] for i, _, _ in found], device=device)
    length = lifted.norm(dim=1)
    features = torch.where(weights[:, None] > 0, lifted / length.clamp_min(1e-6)[:, None], 0.0)
    save(scene.index, Index(features, basis, numbers[best_view]))
    result = {
        "settings": asdict(settings),
        "models": {
            "sam": f"{models.SAM_MODEL}@{models.SAM_REVISION[:7]}",
            "clip": f"{models.CLIP_MODEL}@{models.CLIP_REVISION[:7]}",
        },
        "hardware": hardware(device),
        "images": len(found),
        "regions": len(everything),
        "energy_kept": round(kept, 4),
        "gaussians_seen": round((weights > 0).float().mean().item(), 4),
        "describe_seconds": round(described - start, 1),
        "lift_seconds": round(time.perf_counter() - described, 1),
    }
    scene.record("index", **result)
    return result
