"""Download one Mip-NeRF 360 scene without fetching the whole 12.5 GB archive.

    python benchmarks/download_scene.py room --out data/mipnerf360

Only the images are taken: WorldScan estimates the cameras itself. The project page
gives no licence, so the images are used for metrics only and never redistributed.
"""

from __future__ import annotations

import argparse
import io
import os
import threading
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://storage.googleapis.com/gresearch/refraw360/360_v2.zip"
# Half size for indoor scenes, as in the 3D Gaussian Splatting paper.
SCENES = {name: "images_2" for name in ("room", "counter", "kitchen", "bonsai")}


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
    folder = out / scene / "images"
    folder.mkdir(parents=True, exist_ok=True)
    local = threading.local()

    def archive() -> zipfile.ZipFile:
        if not hasattr(local, "zip"):
            local.zip = zipfile.ZipFile(io.BufferedReader(RemoteFile(URL), 1 << 20))
        return local.zip

    prefix = f"{scene}/{SCENES[scene]}/"
    entries = [e for e in archive().infolist() if e.filename.startswith(prefix) and not e.is_dir()]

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
    parser.add_argument("--out", type=Path, default=Path("data/mipnerf360"))
    arguments = parser.parse_args()
    print(download(arguments.scene, arguments.out))
