"""Read and write Gaussians as the .ply files that splat viewers understand."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from worldscan.gaussians import Gaussians

_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "<i2", "int16": "<i2", "ushort": "<u2", "uint16": "<u2",
    "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4",
    "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
}  # fmt: skip
_MAX_HEADER_BYTES = 64 * 1024


class PlyError(ValueError):
    """The file is not a Gaussian .ply file that WorldScan can read."""


def _property_names(coefficients: int) -> list[str]:
    return [
        *("x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"),
        *(f"f_rest_{i}" for i in range(3 * (coefficients - 1))),
        "opacity",
        *(f"scale_{i}" for i in range(3)),
        *(f"rot_{i}" for i in range(4)),
    ]


def write_ply(path: str | Path, gaussians: Gaussians) -> None:
    """Write a binary .ply. The file appears only once it is complete."""
    path = Path(path)
    n, coefficients = len(gaussians), gaussians.sh.shape[1]
    sh = gaussians.sh.detach().cpu()
    columns = [
        gaussians.means,
        torch.zeros(n, 3),  # normals: unused, but other viewers expect them
        sh[:, 0],
        sh[:, 1:].transpose(1, 2).reshape(n, -1),  # all red, then green, then blue
        gaussians.logit_opacities[:, None],
        gaussians.log_scales,
        gaussians.quats,
    ]
    table = torch.cat([c.detach().cpu().float() for c in columns], dim=1).numpy()
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {n}"]
    header += [f"property float {name}" for name in _property_names(coefficients)]
    header += ["end_header", ""]

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as file:
        file.write("\n".join(header).encode("ascii"))
        file.write(table.astype("<f4").tobytes())
    os.replace(temporary, path)


def _read_header(file) -> tuple[int, np.dtype]:
    if file.readline(16).strip() != b"ply":
        raise PlyError("not a .ply file")
    count, properties, in_vertex, has_format = None, [], False, False
    while True:
        raw = file.readline(1024)
        if not raw or file.tell() > _MAX_HEADER_BYTES:
            raise PlyError("the header is incomplete")
        words = raw.decode("ascii", errors="replace").split()
        if not words or words[0] in ("comment", "obj_info"):
            continue
        if words == ["end_header"]:
            break
        if words[0] == "format":
            if words[1:2] != ["binary_little_endian"]:
                raise PlyError("only binary little-endian files are supported")
            has_format = True
        elif words[0] == "element" and len(words) == 3:
            in_vertex = words[1] == "vertex"
            if in_vertex:
                if not words[2].isdigit():
                    raise PlyError(f"invalid vertex count: {words[2]}")
                count = int(words[2])
            elif count is None:
                raise PlyError("the vertex element must come first")
        elif words[0] == "property" and in_vertex:
            if len(words) != 3 or words[1] not in _TYPES:
                raise PlyError(f"unsupported vertex property: {' '.join(words[1:])}")
            properties.append((words[2], _TYPES[words[1]]))
    if count is None or not has_format:
        raise PlyError("the header has no vertex element or no format")
    if len({name for name, _ in properties}) != len(properties):
        raise PlyError("the header repeats a property")
    return count, np.dtype(properties)


def read_ply(path: str | Path) -> Gaussians:
    """Read a Gaussian .ply file. Raises PlyError when it is malformed."""
    with open(path, "rb") as file:
        count, dtype = _read_header(file)
        available = os.fstat(file.fileno()).st_size - file.tell()
        if available < count * dtype.itemsize:
            raise PlyError(f"the file is cut short: {count} Gaussians announced")
        table = np.frombuffer(file.read(count * dtype.itemsize), dtype=dtype)

    names = set(dtype.names or ())
    rest = sum(name.startswith("f_rest_") for name in names)
    if rest not in (0, 9, 24, 45):
        raise PlyError(f"unexpected number of f_rest properties: {rest}")
    coefficients = rest // 3 + 1
    missing = [
        name
        for name in _property_names(coefficients)
        if name not in names and name not in ("nx", "ny", "nz")
    ]
    if missing:
        raise PlyError(f"missing properties: {', '.join(missing[:5])}")

    def columns(*wanted: str) -> torch.Tensor:
        if not wanted:
            return torch.zeros(count, 0)
        return torch.from_numpy(np.stack([table[n].astype(np.float32) for n in wanted], axis=1))

    dc = columns("f_dc_0", "f_dc_1", "f_dc_2")[:, None]
    higher = columns(*(f"f_rest_{i}" for i in range(rest)))
    gaussians = Gaussians(
        means=columns("x", "y", "z"),
        quats=columns(*(f"rot_{i}" for i in range(4))),
        log_scales=columns(*(f"scale_{i}" for i in range(3))),
        logit_opacities=columns("opacity")[:, 0],
        sh=torch.cat([dc, higher.reshape(count, 3, coefficients - 1).transpose(1, 2)], dim=1),
    )
    if not all(torch.isfinite(t).all() for t in vars(gaussians).values()):
        raise PlyError("the file contains NaN or infinite values")
    return gaussians
