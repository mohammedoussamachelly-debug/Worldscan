"""Gaussian model, spherical harmonics, cameras and .ply files."""

import math

import numpy as np
import pytest
import torch

from worldscan import sh
from worldscan.cameras import look_at
from worldscan.gaussians import Gaussians, quats_to_rotations
from worldscan.ply import PlyError, read_ply, write_ply


def random_gaussians(n: int, degree: int) -> Gaussians:
    rng = torch.Generator().manual_seed(degree)
    return Gaussians(
        means=torch.randn(n, 3, generator=rng),
        quats=torch.randn(n, 4, generator=rng),
        log_scales=torch.randn(n, 3, generator=rng),
        logit_opacities=torch.randn(n, generator=rng),
        sh=torch.randn(n, (degree + 1) ** 2, 3, generator=rng),
    )


def test_sh_basis_is_orthonormal():
    # Gauss-Legendre in z and uniform angles integrate these polynomials exactly.
    z, wz = np.polynomial.legendre.leggauss(8)
    phi = np.arange(16) * 2 * math.pi / 16
    zz, pp = np.meshgrid(z, phi, indexing="ij")
    r = np.sqrt(1 - zz**2)
    directions = torch.tensor(np.stack([r * np.cos(pp), r * np.sin(pp), zz], -1)).reshape(-1, 3)
    weights = torch.tensor(np.repeat(wz, 16) * 2 * math.pi / 16)
    values = sh.basis(directions, 3)
    gram = values.T @ (weights[:, None] * values)
    torch.testing.assert_close(gram, torch.eye(16, dtype=torch.float64), atol=1e-9, rtol=0)


def test_sh_constant_colour_round_trip():
    rgb = torch.tensor([[0.2, 0.5, 0.9]])
    direction = torch.tensor([[0.0, 0.6, 0.8]])
    torch.testing.assert_close(sh.to_rgb(sh.from_rgb(rgb)[:, None], direction), rgb)


def test_quaternions_give_rotations():
    rotations = quats_to_rotations(torch.randn(50, 4, dtype=torch.float64))
    identity = torch.eye(3, dtype=torch.float64).expand(50, 3, 3)
    torch.testing.assert_close(rotations @ rotations.transpose(1, 2), identity)
    torch.testing.assert_close(torch.linalg.det(rotations), torch.ones(50, dtype=torch.float64))
    half = math.sqrt(0.5)
    quarter_turn_z = quats_to_rotations(torch.tensor([[half, 0.0, 0.0, half]]))[0]
    torch.testing.assert_close(
        quarter_turn_z @ torch.tensor([1.0, 0, 0]), torch.tensor([0.0, 1, 0])
    )


def test_look_at_puts_target_ahead_and_up_at_the_top():
    eye, target = torch.tensor([1.0, -1.0, 2.0]), torch.tensor([0.0, -0.5, 0.0])
    pose = look_at(eye, target, torch.tensor([0.0, -1.0, 0.0]))
    ahead = pose[:3, :3] @ target + pose[:3, 3]
    torch.testing.assert_close(ahead, torch.tensor([0.0, 0.0, (target - eye).norm().item()]))
    assert torch.linalg.det(pose[:3, :3]).item() == pytest.approx(1)
    above = pose[:3, :3] @ (target + torch.tensor([0.0, -0.1, 0.0])) + pose[:3, 3]
    assert above[1] < 0  # y points down in the image


@pytest.mark.parametrize("degree", [0, 1, 2, 3])
def test_ply_round_trip(tmp_path, degree):
    original = random_gaussians(17, degree)
    write_ply(tmp_path / "scene.ply", original)
    loaded = read_ply(tmp_path / "scene.ply")
    for name, tensor in vars(original).items():
        assert torch.equal(getattr(loaded, name), tensor), name
    assert list(tmp_path.iterdir()) == [tmp_path / "scene.ply"]


def test_ply_layout_matches_the_standard(tmp_path):
    gaussians = random_gaussians(2, 3)
    write_ply(tmp_path / "scene.ply", gaussians)
    header, data = (tmp_path / "scene.ply").read_bytes().split(b"end_header\n")
    names = [line.split()[2].decode() for line in header.splitlines() if b"property" in line]
    assert len(names) == 62 and len(data) == 2 * 62 * 4
    row = dict(zip(names, np.frombuffer(data, "<f4")[:62], strict=True))
    # f_rest holds 15 red values, then 15 green, then 15 blue.
    assert row["f_rest_1"] == gaussians.sh[0, 2, 0]
    assert row["f_rest_15"] == gaussians.sh[0, 1, 1]
    assert row["rot_0"] == gaussians.quats[0, 0]


def corrupt(data: bytes, case: str) -> bytes:
    return {
        "not a ply": b"hello" + data,
        "empty": b"",
        "cut data": data[:-1],
        "cut header": data[:100],
        "ascii": data.replace(b"binary_little_endian", b"ascii"),
        "missing property": data.replace(b"opacity", b"opacitx"),
        "bad count": data.replace(b"vertex 3", b"vertex -3"),
        "huge count": data.replace(b"vertex 3", b"vertex 999999999999"),
        "nan": data[:-4] + np.array([np.nan], "<f4").tobytes(),
    }[case]


@pytest.mark.parametrize(
    "case",
    ["not a ply", "empty", "cut data", "cut header", "ascii", "missing property", "bad count",
     "huge count", "nan"],
)  # fmt: skip
def test_ply_rejects_bad_files(tmp_path, case):
    path = tmp_path / "scene.ply"
    write_ply(path, random_gaussians(3, 0))
    path.write_bytes(corrupt(path.read_bytes(), case))
    with pytest.raises(PlyError):
        read_ply(path)


def test_gaussians_reject_wrong_shapes():
    with pytest.raises(ValueError, match="quats"):
        Gaussians(torch.zeros(2, 3), torch.zeros(2, 3), torch.zeros(2, 3), torch.zeros(2),
                  torch.zeros(2, 1, 3))  # fmt: skip
