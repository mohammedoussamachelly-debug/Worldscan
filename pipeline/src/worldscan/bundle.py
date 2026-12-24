"""Pack a scene into one file to move it between this computer and Colab."""

from __future__ import annotations

import os
import shutil
import zipfile
import zlib
from pathlib import Path, PurePosixPath

from worldscan.errors import WorldScanError
from worldscan.scene_folder import SceneFolder

_RESULTS = ("scene.ply", "metrics.json")
RESULT = "result.zip"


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


def pack_result(scene: SceneFolder) -> Path:
    """What training made, in one file for the web site: the scene and its search index."""
    out = scene.root / RESULT
    temporary = out.with_name(out.name + ".tmp")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_STORED) as archive:
        archive.write(scene.require(scene.ply, "train"), scene.ply.name)
        archive.write(scene.require(scene.index, "index"), scene.index.name)
    os.replace(temporary, out)
    return out


def unpack_result(result: Path, ply: Path, index: Path, limit: int) -> None:
    """Take the two files out of a result, which may come from a stranger.

    No name in the archive is used as a path, and no file can grow past `limit` bytes.
    """
    try:
        with zipfile.ZipFile(result) as archive:
            for name, out in (("scene.ply", ply), ("index.npz", index)):
                if archive.getinfo(name).file_size > limit:
                    raise WorldScanError(f"{name} is too large")
                with archive.open(name) as source, open(out, "wb") as target:
                    shutil.copyfileobj(source, target, 1024**2)
    except KeyError:
        raise WorldScanError(
            "the .zip file is incomplete, it needs scene.ply and index.npz"
        ) from None
    except (zipfile.BadZipFile, NotImplementedError, RuntimeError, zlib.error, EOFError):
        raise WorldScanError("the .zip file is damaged") from None
