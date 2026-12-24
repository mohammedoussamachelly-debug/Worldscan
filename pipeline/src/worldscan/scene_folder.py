"""The scene folder: every step reads its input from it and writes its output to it.

scene/
  manifest.json     settings, results and software versions of every step
  frames/           selected video frames
  colmap/           COLMAP database and sparse model
  dataset/          undistorted images, cameras.json, points.npy: input of training
  checkpoints/      training state, to resume after an interruption
  scene.ply         the result
  scene.wsplat      the same scene, small enough for the web
  index.npz         a feature per Gaussian, for text search
"""

from __future__ import annotations

import json
import os
import platform
import time
from importlib import metadata
from pathlib import Path
from typing import Any

from worldscan.errors import WorldScanError

_PACKAGES = (
    "torch",
    "gsplat",
    "pycolmap",
    "numpy",
    "opencv-python-headless",
    "lpips",
    "transformers",
    "open_clip_torch",
)


def write_json(path: Path, value: Any) -> None:
    """Write JSON so that an interruption never leaves a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def software_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for package in _PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    return versions


class SceneFolder:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.frames = self.root / "frames"
        self.colmap = self.root / "colmap"
        self.dataset = self.root / "dataset"
        self.checkpoints = self.root / "checkpoints"
        self.ply = self.root / "scene.ply"
        self.compact = self.root / "scene.wsplat"
        self.index = self.root / "index.npz"
        self.bundle = self.root / "bundle.zip"
        self.manifest_path = self.root / "manifest.json"

    def manifest(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            return {"steps": {}}
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def record(self, step: str, **details: Any) -> None:
        manifest = self.manifest()
        manifest["steps"][step] = {
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "versions": software_versions(),
            **details,
        }
        write_json(self.manifest_path, manifest)

    def require(self, path: Path, step: str) -> Path:
        if not path.exists():
            raise WorldScanError(f"{path} is missing. Run `worldscan {step}` first.")
        return path
