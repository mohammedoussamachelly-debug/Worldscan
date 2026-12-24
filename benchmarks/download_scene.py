"""Download the images of one public scene without fetching the whole archive.

    python benchmarks/download_scene.py room           # Mip-NeRF 360, for metrics
    python benchmarks/download_scene.py berlin-living  # Zip-NeRF, for the demo

Only the images are taken: WorldScan estimates the cameras itself.

The page of Mip-NeRF 360 gives no licence, so its images are used for metrics only and
never redistributed. The Zip-NeRF scenes are released under CC BY 4.0 (stated on
https://smerf-3d.github.io), so scenes made from them can be shown, with attribution.
"""

from __future__ import annotations

import argparse
import io
import os
import re
import threading
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

BUCKET = "https://storage.googleapis.com/gresearch/refraw360/"


@dataclass(frozen=True)
class Source:
    archive: str
    folder: str  # inside the archive
    out: str
    # First and last number of the photos to take; empty for all of them.
    photos: tuple[tuple[int, int], ...] = ()

    def wants(self, name: str) -> bool:
        if not name.startswith(self.folder) or name.endswith("/"):
            return False
        number = re.search(r"(\d+)\.\w+$", name)
        return not self.photos or (
            number is not None and any(a <= int(number[1]) <= b for a, b in self.photos)
        )


SCENES = {
    # Half size for indoor scenes, as in the 3D Gaussian Splatting paper.
    name: Source("360_v2.zip", f"{name}/images_2/", "mipnerf360")
    for name in ("room", "counter", "kitchen", "bonsai")
}
# One room of the Berlin flat, at half size (2000 pixels wide).
SCENES["berlin-living"] = Source(
    "zipnerf-undistorted/berlin.zip", "berlin/images_2/", "zipnerf", ((1121, 1394), (1546, 1564))
)


class RemoteFile(io.RawIOBase):
    """A read-only file that fetches the byte ranges it is asked for."""

    def __init__(self, url: str):
        self.url, self.position = url, 0
        request = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(request, timeout=60) as response:
            self.size = int(response.headers["Content-Length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = base + offset
        return self.position

    def readinto(self, buffer) -> int:
        end = min(self.size, self.position + len(buffer))
        if end <= self.position:
            return 0
        header = {"Range": f"bytes={self.position}-{end - 1}"}
        request = urllib.request.Request(self.url, headers=header)
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
        buffer[: len(data)] = data
        self.position += len(data)
        return len(data)


def download(scene: str, out: Path) -> Path:
    source = SCENES[scene]
    folder = out / source.out / scene / "images"
    folder.mkdir(parents=True, exist_ok=True)
    local = threading.local()

    def archive() -> zipfile.ZipFile:
        if not hasattr(local, "zip"):
            local.zip = zipfile.ZipFile(
                io.BufferedReader(RemoteFile(BUCKET + source.archive), 1 << 20)
            )
        return local.zip

    entries = [entry for entry in archive().infolist() if source.wants(entry.filename)]

    def fetch(entry: zipfile.ZipInfo) -> None:
        target = folder / Path(entry.filename).name
        if target.exists() and target.stat().st_size == entry.file_size:
            return
        temporary = target.with_name(target.name + ".tmp")
        temporary.write_bytes(archive().read(entry))  # also verifies the checksum
        os.replace(temporary, target)

    with ThreadPoolExecutor(8) as pool:
        for done, _ in enumerate(pool.map(fetch, entries), 1):
            if done % 50 == 0 or done == len(entries):
                print(f"{done}/{len(entries)} images", flush=True)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scene", choices=sorted(SCENES))
    parser.add_argument("--out", type=Path, default=Path("data"))
    arguments = parser.parse_args()
    print(download(arguments.scene, arguments.out))
