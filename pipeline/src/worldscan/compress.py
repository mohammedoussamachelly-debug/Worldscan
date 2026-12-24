"""Make a scene small enough for the web.

1. Prune: remove the Gaussians that contribute least to the training images.
2. Order: the most important Gaussians first, in layers; inside a layer, neighbours together.
3. Quantise: positions, scales and base colours relative to blocks of 256 neighbours,
   rotations in 32 bits, view-dependent colour as an entry of a shared codebook.
4. Pack: each layer is compressed with gzip, which every browser can read.

A viewer can show the first layer as soon as it arrives. `docs/wsplat.md` describes the file.
"""

from __future__ import annotations

import gzip
import json
import math
import os
import struct
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from worldscan.dataset import TEST_EVERY, read_cameras
from worldscan.errors import WorldScanError
from worldscan.gaussians import Gaussians
from worldscan.lift import fragments
from worldscan.ply import read_ply
from worldscan.scene_folder import SceneFolder

MAGIC = b"WSPLAT01"
BLOCK = 256


@dataclass(frozen=True)
class CompressSettings:
    keep_weight: float = 0.999  # share of all contributions that the kept Gaussians must have
    codebook: int = 16384  # entries for the view-dependent colour; 0 removes it
    codebook_steps: int = 12
    first_layer: float = 0.15  # share of the Gaussians in the first layer; each next one doubles
    max_side: int = 800  # of the images that decide the importance
    seed: int = 0


@torch.no_grad()
def importance(gaussians: Gaussians, cameras) -> Tensor:
    """Total contribution [N] of each Gaussian to the pixels of the images."""
    total = torch.zeros(len(gaussians), device=gaussians.means.device)
    for camera in cameras:
        for part in fragments(gaussians, camera.to(total.device)):
            total.index_add_(0, part.gaussian, part.weight)
    return total


def choose(weights: Tensor, keep_weight: float) -> Tensor:
    """Indices of the fewest Gaussians that hold this share of all contributions, best first."""
    ordered, index = weights.sort(descending=True, stable=True)
    seen = int((ordered > 0).sum())
    if seen == 0:
        raise WorldScanError("No Gaussian is visible in the images.")
    share = ordered.double().cumsum(0) / ordered.double().sum()
    count = min(seen, int((share < keep_weight).sum()) + 1)
    return index[:count]


def morton(points: Tensor) -> Tensor:
    """A number per point such that points with close numbers are close in space (Z-order)."""
    low, high = points.aminmax(dim=0)
    cells = ((points - low) / (high - low).clamp_min(1e-9) * (2**21 - 1)).long()
    code = torch.zeros(len(points), dtype=torch.long, device=points.device)
    for axis in range(3):
        v = cells[:, axis]
        for shift, mask in ((32, 0x1F00000000FFFF), (16, 0x1F0000FF0000FF),
                            (8, 0x100F00F00F00F00F), (4, 0x10C30C30C30C30C3),
                            (2, 0x1249249249249249)):  # fmt: skip
            v = (v | (v << shift)) & mask
        code |= v << axis
    return code


def layers(count: int, first: float) -> list[int]:
    """Sizes of the layers. Whole blocks, except in the last one."""
    sizes, size = [], max(BLOCK, round(count * first / BLOCK) * BLOCK)
    while count - sum(sizes) > size * 1.5:
        sizes.append(size)
        size *= 2
    return [*sizes, count - sum(sizes)]


def codebook(values: Tensor, weights: Tensor, settings: CompressSettings) -> tuple[Tensor, Tensor]:
    """Weighted k-means. Returns the entries [K, D] and the entry of each row [N]."""
    count = min(settings.codebook, len(values))
    rng = torch.Generator().manual_seed(settings.seed)
    pool = torch.multinomial(
        weights.cpu().double().clamp_min(1e-12)[:: max(1, len(values) // 2**22)], count,
        generator=rng,
    )  # fmt: skip
    entries = values[pool.to(values.device) * max(1, len(values) // 2**22)].clone()

    def nearest() -> tuple[Tensor, Tensor]:
        found, distances = [], []
        norms = entries.square().sum(1)
        for part in values.split(16384):
            distance = part.square().sum(1, keepdim=True) - 2 * part @ entries.T + norms
            low = distance.min(1)
            found.append(low.indices)
            distances.append(low.values)
        return torch.cat(found), torch.cat(distances)

    for _ in range(settings.codebook_steps):
        member, distance = nearest()
        mass = torch.zeros(count, device=values.device).index_add_(0, member, weights)
        sums = torch.zeros_like(entries).index_add_(0, member, values * weights[:, None])
        used = mass > 0
        entries[used] = sums[used] / mass[used, None]
        # Entries that nobody uses move to the rows that are described worst.
        empty = (~used).nonzero()[:, 0]
        if len(empty):
            entries[empty] = values[(distance * weights).topk(len(empty)).indices]
    return entries, nearest()[0]


def _to_blocks(values: np.ndarray, levels: int) -> tuple[np.ndarray, np.ndarray]:
    """Whole numbers 0..levels between the lowest and highest value of each block."""
    starts = np.arange(0, len(values), BLOCK)
    low = np.minimum.reduceat(values, starts).astype("<f4")
    high = np.maximum.reduceat(values, starts).astype("<f4")
    owner = np.arange(len(values)) // BLOCK
    span = np.maximum(high - low, 1e-12)[owner]
    whole = np.clip(np.rint((values - low[owner]) / span * levels), 0, levels)
    return whole, np.concatenate([low, high], axis=1)


def _from_blocks(whole: np.ndarray, limits: np.ndarray, levels: int) -> np.ndarray:
    owner, width = np.arange(len(whole)) // BLOCK, limits.shape[1] // 2
    low, high = limits[:, :width][owner], limits[:, width:][owner]
    return low + whole.astype(np.float32) / levels * (high - low)


def pack_rotations(quats: np.ndarray) -> np.ndarray:
    """The largest part is left out: it follows from the others. 2 bits say which; 3 x 10 bits."""
    q = quats / np.linalg.norm(quats, axis=1, keepdims=True).clip(1e-12)
    largest = np.abs(q).argmax(1)
    q = q * np.where(np.take_along_axis(q, largest[:, None], 1) < 0, -1, 1)
    others = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])[largest]
    small = np.take_along_axis(q, others, 1) * math.sqrt(2)  # each is within -1..1
    whole = np.rint((small + 1) / 2 * 1023).clip(0, 1023).astype(np.uint32)
    return (largest.astype(np.uint32) << 30 | whole[:, 0] << 20 | whole[:, 1] << 10
            | whole[:, 2]).astype("<u4")  # fmt: skip


def unpack_rotations(packed: np.ndarray) -> np.ndarray:
    largest = (packed >> 30).astype(np.int64)
    whole = np.stack([packed >> 20 & 1023, packed >> 10 & 1023, packed & 1023], axis=1)
    small = (whole.astype(np.float32) / 1023 * 2 - 1) / math.sqrt(2)
    q = np.zeros((len(packed), 4), dtype=np.float32)
    others = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])[largest]
    np.put_along_axis(q, others, small, 1)
    rest = np.sqrt(np.maximum(0, 1 - (small**2).sum(1)))
    np.put_along_axis(q, largest[:, None], rest[:, None], 1)
    return q


def _planes(whole: np.ndarray, kind: str) -> bytes:
    """All first bytes of the first column, then all second bytes...: gzip likes repetition."""
    columns = np.ascontiguousarray(whole.reshape(len(whole), -1).T.astype(kind))
    raw = columns.view(np.uint8).reshape(len(columns), len(whole), -1)
    return raw.transpose(0, 2, 1).tobytes()


class _Reader:
    def __init__(self, data: bytes):
        self.data, self.at = data, 0

    def planes(self, count: int, columns: int, kind: str) -> np.ndarray:
        size = np.dtype(kind).itemsize
        length = count * columns * size
        raw = np.frombuffer(self.data, np.uint8, length, self.at)
        self.at += length
        raw = np.ascontiguousarray(raw.reshape(columns, size, count).transpose(0, 2, 1))
        return raw.view(kind).reshape(columns, count).T


def encode(gaussians: Gaussians, entries: Tensor | None, member: Tensor | None, sizes) -> bytes:
    """Gaussians in their final order to the bytes of a .wsplat file."""
    table = {k: v.detach().cpu().float().numpy() for k, v in vars(gaussians).items()}
    parts, at = [], 0
    for size in sizes:
        part = slice(at, at + size)
        position, position_limits = _to_blocks(table["means"][part], 65535)
        scale, scale_limits = _to_blocks(table["log_scales"][part], 255)
        colour, colour_limits = _to_blocks(table["sh"][part, 0], 255)
        opacity = 1 / (1 + np.exp(-table["logit_opacities"][part]))
        body = [
            _planes(np.concatenate([position_limits, scale_limits, colour_limits], 1), "<f4"),
            _planes(position, "<u2"),
            _planes(scale, "u1"),
            _planes(colour, "u1"),
            _planes(np.rint(opacity * 255), "u1"),
            _planes(pack_rotations(table["quats"][part]), "<u4"),
        ]
        if member is not None:
            body.append(_planes(member[part].cpu().numpy(), "<u2"))
        parts.append(gzip.compress(b"".join(body), 9, mtime=0))
        at += size

    book, limits = b"", 0.0
    if entries is not None:
        values = entries.cpu().numpy()
        # The few extreme values are cut off, which leaves finer steps for all the others.
        limits = float(np.quantile(np.abs(values), 0.9995))
        book = gzip.compress(_planes(np.rint(values / limits * 127).clip(-127, 127), "i1"), 9,
                             mtime=0)  # fmt: skip
    header = {
        "count": len(gaussians),
        "block": BLOCK,
        "coefficients": 1 if entries is None else gaussians.sh.shape[1],
        "codebook": {"entries": 0 if entries is None else len(entries), "limit": limits,
                     "bytes": len(book)},
        "layers": [{"count": s, "bytes": len(p)} for s, p in zip(sizes, parts, strict=True)],
    }  # fmt: skip
    text = json.dumps(header, separators=(",", ":")).encode()
    return b"".join([MAGIC, struct.pack("<I", len(text)), text, book, *parts])


def decode(data: bytes) -> Gaussians:
    """The reference decoder. The viewer has its own, and a test compares the two."""
    if data[:8] != MAGIC:
        raise WorldScanError("This is not a .wsplat file.")
    (length,) = struct.unpack_from("<I", data, 8)
    header = json.loads(data[12 : 12 + length])
    at, coefficients, book = 12 + length, header["coefficients"], header["codebook"]
    entries = None
    if book["entries"]:
        raw = _Reader(gzip.decompress(data[at : at + book["bytes"]]))
        whole = raw.planes(book["entries"], 3 * (coefficients - 1), "i1")
        entries = whole.astype(np.float32) / 127 * book["limit"]
    at += book["bytes"]
    columns: list[list[np.ndarray]] = [[], [], [], [], []]
    for layer in header["layers"]:
        count, blocks = layer["count"], math.ceil(layer["count"] / BLOCK)
        reader = _Reader(gzip.decompress(data[at : at + layer["bytes"]]))
        at += layer["bytes"]
        limits = reader.planes(blocks, 18, "<f4")
        means = _from_blocks(reader.planes(count, 3, "<u2"), limits[:, :6], 65535)
        scales = _from_blocks(reader.planes(count, 3, "u1"), limits[:, 6:12], 255)
        colour = _from_blocks(reader.planes(count, 3, "u1"), limits[:, 12:], 255)
        opacity = reader.planes(count, 1, "u1")[:, 0].astype(np.float32) / 255
        quats = unpack_rotations(reader.planes(count, 1, "<u4")[:, 0])
        sh = np.zeros((count, coefficients, 3), dtype=np.float32)
        sh[:, 0] = colour
        if entries is not None:
            member = reader.planes(count, 1, "<u2")[:, 0]
            sh[:, 1:] = entries[member].reshape(count, coefficients - 1, 3)
        opacity = opacity.clip(1e-6, 1 - 1e-6)
        for column, value in zip(
            columns, (means, quats, scales, np.log(opacity / (1 - opacity)), sh), strict=True
        ):
            column.append(value)
    return Gaussians(*(torch.from_numpy(np.concatenate(c).astype(np.float32)) for c in columns))


@torch.no_grad()
def compress(
    gaussians: Gaussians, weights: Tensor, settings: CompressSettings
) -> tuple[bytes, Tensor]:
    """The file, and which original Gaussian each of its Gaussians was."""
    if settings.codebook > 65536:
        raise WorldScanError("The codebook can have at most 65536 entries.")
    kept = choose(weights, settings.keep_weight)
    sizes = layers(len(kept), settings.first_layer)
    kept = torch.cat([k[morton(gaussians.means[k]).argsort()] for k in kept.split(sizes)])
    chosen = gaussians.map(lambda t: t[kept])
    entries = member = None
    if settings.codebook and gaussians.sh.shape[1] > 1:
        entries, member = codebook(chosen.sh[:, 1:].flatten(1), weights[kept], settings)
    return encode(chosen, entries, member, sizes), kept


def write(path: Path, data: bytes) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def _order_path(scene: SceneFolder) -> Path:
    return scene.root / "wsplat-order.npy"


def load_order(scene: SceneFolder) -> Tensor:
    """For each Gaussian of scene.wsplat, its number in scene.ply."""
    path = scene.require(_order_path(scene), "compress")
    if scene.ply.stat().st_mtime > scene.compact.stat().st_mtime:
        raise WorldScanError("scene.ply is newer than scene.wsplat: compress it again.")
    return torch.from_numpy(np.load(path, allow_pickle=False).astype(np.int64))


def run(scene: SceneFolder, settings: CompressSettings | None = None) -> dict:
    settings = settings or CompressSettings()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gaussians = read_ply(scene.require(scene.ply, "train")).map(lambda t: t.to(device))
    everything = read_cameras(scene.dataset)
    # Only training images decide what is kept, so that the test images stay a fair test.
    cameras = [c for i, c in enumerate(everything) if i % TEST_EVERY]
    start = time.perf_counter()
    weights = importance(gaussians, [c.resized(settings.max_side) for c in cameras])
    data, kept = compress(gaussians, weights, settings)
    order = _order_path(scene)
    with open(order.with_name("wsplat-order.tmp"), "wb") as file:
        np.save(file, kept.cpu().numpy().astype(np.uint32))
    os.replace(file.name, order)
    write(scene.compact, data)
    result = {
        "settings": asdict(settings),
        "gaussians": len(kept),
        "gaussians_before": len(gaussians),
        "megabytes": round(len(data) / 1e6, 2),
        "smaller": round(scene.ply.stat().st_size / len(data), 1),
        "bytes_per_gaussian": round(len(data) / len(kept), 1),
        "seconds": round(time.perf_counter() - start, 1),
    }
    scene.record("compress", **result)
    return result
