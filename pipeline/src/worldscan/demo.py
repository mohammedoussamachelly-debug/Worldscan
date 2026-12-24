"""The example room: a finished room that the web site downloads the first time it starts.

Somebody who just cloned the repository can then walk and search without training anything.
The file is too large for git, so it is attached to a release on GitHub.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import threading
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path

from worldscan.errors import WorldScanError
from worldscan.library import Library, make_preview
from worldscan.scene_folder import SceneFolder

log = logging.getLogger("worldscan")

URL = (
    "https://github.com/mohammedoussamachelly-debug/Worldscan"
    "/releases/download/demo-room-v1/berlin-living.zip"
)
SHA256 = "c22642e9011846616fede3b24cc1ad29c97e630d882c46049a17822ce11a8786"
ID = "berlin-living"
TITLE = "Living room in Berlin"
CREDIT = "Photos: Zip-NeRF dataset (Google Research), CC BY 4.0, turned into 3D Gaussians"
CREDIT_URL = "https://smerf-3d.github.io"

# scene.wsplat comes after scene.ply: when it is older, the site takes it for outdated.
_PARTS = (
    "scene.ply", "index.npz", "wsplat-order.npy", "scene.wsplat", "dataset/cameras.json",
    "preview.jpg",
)  # fmt: skip


def pack(scene: SceneFolder, out: Path) -> str:
    """Make the file to attach to the release. Returns its SHA-256."""
    preview = out.with_suffix(".jpg")
    make_preview(scene, preview)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as archive:
        for name in _PARTS[:-1]:
            archive.write(scene.root / name, name)
        archive.write(preview, _PARTS[-1])
        archive.writestr("CREDIT.txt", f"{CREDIT}\n{CREDIT_URL}\n")
    preview.unlink()
    with open(out, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _download(url: str, sha256: str, out: Path) -> None:
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=60) as reply, open(out, "wb") as file:
        while chunk := reply.read(1024**2):
            digest.update(chunk)
            file.write(chunk)
    if digest.hexdigest() != sha256:
        raise WorldScanError("The example room is not the expected file.")


def install(library: Library, url: str, sha256: str) -> None:
    """Add the example room to the gallery, unless it is there already."""
    if library.get(ID):
        return
    folder = library.scene(ID).root
    shutil.rmtree(folder, ignore_errors=True)  # the site stopped during an earlier download
    (folder / "dataset").mkdir(parents=True)
    packed = folder / "download.tmp"
    try:
        _download(url, sha256, packed)
        with zipfile.ZipFile(packed) as archive:
            for name in _PARTS:
                with archive.open(name) as source, open(folder / name, "wb") as target:
                    shutil.copyfileobj(source, target, 1024**2)
        os.remove(packed)
        library.add(ID, TITLE, "ready", public=1, credit=CREDIT, credit_url=CREDIT_URL)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise


class Demo:
    """Installs the room in the background, so that the site opens at once."""

    def __init__(self, library: Library, url: str | None = None, sha256: str | None = None):
        self.library, self.url, self.sha256 = library, url or URL, sha256 or SHA256
        self.state = "ready" if library.get(ID) else "downloading"
        self.preparing = True  # the text model is not loaded yet

    def start(self, warm_up: Callable[[str], object]) -> None:
        threading.Thread(target=self.run, args=(warm_up,), name="demo", daemon=True).start()

    def run(self, warm_up: Callable[[str], object]) -> None:
        try:
            self._run(warm_up)
        finally:
            self.preparing = False

    def _run(self, warm_up: Callable[[str], object]) -> None:
        try:
            install(self.library, self.url, self.sha256)
            self.state = "ready"
        except Exception as error:  # the site is useful without it
            self.state = "failed"
            log.warning("The example room could not be downloaded: %s", error)
            return
        try:
            warm_up(ID)  # downloads the text model now, and not during the first search
        except Exception as error:
            log.warning("Search could not be prepared: %s", error)
