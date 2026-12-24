"""Estimate where the camera was for each frame, with COLMAP (through pycolmap)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import asdict, dataclass, replace
from itertools import combinations
from pathlib import Path

import numpy as np
import pycolmap
import torch

from worldscan.cameras import Camera
from worldscan.dataset import save_cameras
from worldscan.errors import WorldScanError
from worldscan.scene_folder import SceneFolder, write_json

_IMAGE_TYPES = {".jpg", ".jpeg", ".png"}


class TooFewCameras(WorldScanError):
    """The images could not be connected. Matching more pairs may still help."""


@dataclass(frozen=True)
class PoseSettings:
    neighbours: int = 10  # each frame is matched with this many following frames
    loop_every: int = 5  # every 5th frame is matched with all the others of this kind
    max_features: int = 8192
    solver_threads: int = 4  # limits memory above 100 images; COLMAP decides below that
    matching_threads: int = 8  # each needs up to about 256 MB for 8192 features
    extraction_threads: int = 4  # each needs up to about 1 GB of memory for a 1600-pixel image
    min_inliers: int = 15  # matching points for two images to count as overlapping
    min_registered: float = 0.7  # share of the frames that must get a camera
    exhaustive: bool = False  # match all pairs: slower, also used when the default fails
    seed: int = 0


def image_pairs(names: list[str], settings: PoseSettings) -> list[tuple[str, str]]:
    """Frames close in time, plus sparse all-to-all pairs that recognise a place seen before."""
    if settings.exhaustive:
        return list(combinations(names, 2))
    count = len(names)
    pairs = {
        (i, j) for i in range(count) for j in range(i + 1, min(count, i + settings.neighbours + 1))
    }
    pairs |= set(combinations(range(0, count, settings.loop_every), 2))
    return [(names[i], names[j]) for i, j in sorted(pairs)]


def _fingerprint(images: Path, names: list[str], settings: PoseSettings) -> str:
    """Identify the matching work: same photos and same settings give the same value."""
    photos = [(n, (images / n).stat().st_size, (images / n).stat().st_mtime_ns) for n in names]
    options = (settings.neighbours, settings.loop_every, settings.max_features,
               settings.exhaustive, settings.seed)  # fmt: skip
    return hashlib.sha256(json.dumps([photos, options]).encode()).hexdigest()


def _threads(wanted: int, each_mb: int) -> int:
    """Fewer threads when they would not fit in the free memory, as in a small container."""
    threads = min(wanted, os.cpu_count() or 1)
    try:
        lines = Path("/proc/meminfo").read_text().splitlines()
        free = next(int(line.split()[1]) for line in lines if line.startswith("MemAvailable:"))
    except (OSError, StopIteration):
        return threads  # not Linux
    return max(1, min(threads, free // 1024 // each_mb))


def _match(database: Path, images: Path, names: list[str], settings: PoseSettings) -> int:
    """Find and match features. Returns the number of image pairs that really overlap."""
    pycolmap.set_random_seed(settings.seed)
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.sift.max_num_features = settings.max_features
    extraction.num_threads = _threads(settings.extraction_threads, 1024)
    # One phone and one zoom level: sharing one camera makes the estimate much more stable.
    pycolmap.extract_features(
        database, images, names, camera_mode=pycolmap.CameraMode.SINGLE,
        extraction_options=extraction,
    )  # fmt: skip
    pair_list = database.with_name("pairs.txt")
    pair_list.write_text(
        "".join(f"{a} {b}\n" for a, b in image_pairs(names, settings)), encoding="utf-8"
    )
    pairing = pycolmap.ImportedPairingOptions()
    pairing.match_list_path = pair_list
    matching = pycolmap.FeatureMatchingOptions()
    matching.num_threads = _threads(settings.matching_threads, 256)
    pycolmap.match_image_pairs(database, matching_options=matching, pairing_options=pairing)
    with pycolmap.Database.open(database) as opened:
        _, inliers = opened.read_two_view_geometry_num_inliers()
    return sum(count >= settings.min_inliers for count in inliers)


def _export(sparse: Path, images: Path, out: Path) -> None:
    """Remove lens distortion and write the training dataset."""
    undistorted = out.with_name("undistorted")
    pycolmap.undistort_images(undistorted, sparse, images, jpeg_quality=95)
    model = pycolmap.Reconstruction(undistorted / "sparse")
    cameras = []
    for image_id in model.reg_image_ids():
        image = model.image(image_id)
        camera = model.camera(image.camera_id)
        if camera.model_name != "PINHOLE":
            raise RuntimeError(f"unexpected camera model {camera.model_name}")
        pose = np.eye(4)
        pose[:3] = image.cam_from_world().matrix()
        fx, fy, cx, cy = (float(p) for p in camera.params)
        cameras.append(
            Camera(torch.from_numpy(pose), fx, fy, cx, cy, camera.width, camera.height, image.name)
        )
    points = list(model.points3D.values())
    xyz = torch.from_numpy(np.array([p.xyz for p in points], dtype=np.float32))
    rgb = torch.from_numpy(np.array([p.color for p in points], dtype=np.float32) / 255)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir()
    os.replace(undistorted / "images", out / "images")
    save_cameras(out, sorted(cameras, key=lambda c: c.name), xyz, rgb)
    shutil.rmtree(undistorted)


def _finished_matching(scene: SceneFolder, fingerprint: str) -> dict | None:
    done = scene.colmap / "matching.json"
    if not done.exists() or not (scene.colmap / "database.db").exists():
        return None
    finished = json.loads(done.read_text())
    return finished if finished.get("fingerprint") == fingerprint else None


def run(
    scene: SceneFolder,
    images: Path | None = None,
    settings: PoseSettings | None = None,
    *,
    log=print,
) -> dict:
    """Estimate the cameras. If too few are found, try once more with all image pairs."""
    settings = settings or PoseSettings()
    images = images or scene.require(scene.frames, "frames")
    if not images.is_dir():
        raise WorldScanError(f"{images} is not a folder.")
    names = sorted(p.name for p in images.iterdir() if p.suffix.lower() in _IMAGE_TYPES)
    if len(names) < 3:
        raise WorldScanError(f"{images} holds {len(names)} images, at least 3 are needed.")
    if any(" " in name for name in names):
        raise WorldScanError("Image names must not contain spaces.")

    everything = replace(settings, exhaustive=True)
    if len(image_pairs(names, settings)) == len(image_pairs(names, everything)):
        return _solve(scene, images, names, settings)
    if _finished_matching(scene, _fingerprint(images, names, everything)):
        return _solve(scene, images, names, everything)  # continue an interrupted second try
    try:
        return _solve(scene, images, names, settings)
    except TooFewCameras as error:
        log(f"{str(error).split('. ')[0]}. Trying again with all image pairs, which is slower.")
        return _solve(scene, images, names, everything)


def _solve(scene: SceneFolder, images: Path, names: list[str], settings: PoseSettings) -> dict:
    database, sparse = scene.colmap / "database.db", scene.colmap / "sparse"
    fingerprint = _fingerprint(images, names, settings)
    finished = _finished_matching(scene, fingerprint)
    if finished:
        pairs = finished["pairs"]  # an earlier run stopped later: keep its slowest part
        shutil.rmtree(sparse, ignore_errors=True)
    else:
        shutil.rmtree(scene.colmap, ignore_errors=True)
        scene.colmap.mkdir(parents=True)
        pairs = _match(database, images, names, settings)
        write_json(scene.colmap / "matching.json", {"fingerprint": fingerprint, "pairs": pairs})
    sparse.mkdir()
    advice = (
        "Film again: move slowly, overlap the views, keep textured objects in the "
        "frame, and avoid pointing at bare walls, mirrors or windows."
    )
    if pairs < len(names) - 1:
        raise TooFewCameras(
            f"Too few matches: only {pairs} image pairs overlap for {len(names)} images. {advice}"
        )
    options = pycolmap.IncrementalPipelineOptions()
    options.random_seed = settings.seed
    options.num_threads = settings.solver_threads if len(names) > 100 else -1
    try:
        models = pycolmap.incremental_mapping(database, images, sparse, options)
    except MemoryError:
        raise WorldScanError(
            "Not enough memory to solve the cameras. Close other programs, make sure Windows "
            "has a page file, and run the same command again: the matching is kept."
        ) from None
    best = max(models, key=lambda i: models[i].num_reg_images(), default=None)
    registered = models[best].num_reg_images() if best is not None else 0
    if registered < settings.min_registered * len(names):
        raise TooFewCameras(
            f"Cameras were found for only {registered} of {len(names)} images "
            f"({registered / len(names):.0%}, minimum {settings.min_registered:.0%}). {advice}"
        )
    model = models[best]
    _export(sparse / str(best), images, scene.dataset)
    result = {
        "settings": asdict(settings),
        "images": len(names),
        "registered": registered,
        "overlapping_pairs": pairs,
        "points": model.num_points3D(),
        "reprojection_error_px": round(model.compute_mean_reprojection_error(), 3),
    }
    scene.record("poses", **result)
    return result
