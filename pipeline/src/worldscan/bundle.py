"""Pack a scene into one file to move it between this computer and Colab."""

from __future__ import annotations

import os
import zipfile
from pathlib import Path, PurePosixPath

from worldscan.errors import WorldScanError
from worldscan.scene_folder import SceneFolder

_RESULTS = ("scene.ply", "metrics.json")


def pack(scene: SceneFolder) -> Path:
    scene.require(scene.dataset / "cameras.json", "poses")
    files = [scene.manifest_path, *sorted(p for p in scene.dataset.rglob("*") if p.is_file())]
    files += [scene.root / name for name in _RESULTS if (scene.root / name).exists()]
    temporary = scene.bundle.with_name(scene.bundle.name + ".tmp")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_STORED) as archive:  # JPEG is compressed
        for file in files:
            archive.write(file, file.relative_to(scene.root).as_posix())
    os.replace(temporary, scene.bundle)
    return scene.bundle


def unpack(bundle: Path, scene: SceneFolder) -> None:
    with zipfile.ZipFile(bundle) as archive:
        for name in archive.namelist():
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
                raise WorldScanError(f"Unsafe path in the bundle: {name}")
        archive.extractall(scene.root)
