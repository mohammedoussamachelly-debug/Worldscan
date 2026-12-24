"""The compact format: what is lost is small and bounded, and bad files are refused."""

import numpy as np
import pytest
import torch

from worldscan import compress as c
from worldscan.errors import WorldScanError
from worldscan.metrics import psnr
from worldscan.render import render_reference
from worldscan.synthetic import make_scene


@pytest.fixture(scope="module")
def room():
    made = make_scene(count=1200, views=8)
    # View-dependent colour at full detail, with only a few different patterns.
    rng = torch.Generator().manual_seed(1)
    patterns = 0.1 * torch.randn(16, 15, 3, generator=rng)
    pick = torch.randint(0, 16, (1200,), generator=rng)
    made.gaussians.sh = torch.cat([made.gaussians.sh[:, :1], patterns[pick]], dim=1)
    return made


@pytest.fixture(scope="module")
def weights(room):
    return c.importance(room.gaussians, room.cameras)


def test_the_compact_scene_looks_the_same(room, weights):
    data, kept = c.compress(room.gaussians, weights, c.CompressSettings(codebook=64))
    decoded = c.decode(data)
    assert len(decoded) == len(kept) == len(kept.unique())
    assert len(data) < 1200 * 248 / 5
    for camera in room.cameras[:3]:
        a, b = (render_reference(g, camera).rgb for g in (room.gaussians, decoded))
        assert psnr(b, a) > 40


def test_values_stay_within_half_a_step(room):
    g = room.gaussians
    d = c.decode(c.encode(g, None, None, [512, 688]))
    steps = (g.means.amax(0) - g.means.amin(0)) / 65535
    assert ((d.means - g.means).abs() <= steps * 0.51 + 1e-6).all()
    steps = (g.log_scales.amax(0) - g.log_scales.amin(0)) / 255
    assert ((d.log_scales - g.log_scales).abs() <= steps * 0.51 + 1e-5).all()
    assert (d.opacities - g.opacities).abs().max() <= 0.51 / 255
    assert d.sh.shape == (1200, 1, 3)


def test_rotations_survive_in_32_bits():
    rng = np.random.default_rng(0)
    q = rng.normal(size=(5000, 4)).astype(np.float32)
    q[:4] = np.eye(4)
    q[4:8] = -np.eye(4)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    back = c.unpack_rotations(c.pack_rotations(q))
    assert np.abs((q * back).sum(1)).min() > 0.99999


def test_pruning_keeps_the_share_that_was_asked_and_drops_the_invisible():
    weights = torch.tensor([0.0, 5, 1, 0, 3, 1])
    assert c.choose(weights, 0.8).tolist() == [1, 4]
    assert sorted(c.choose(weights, 1.0).tolist()) == [1, 2, 4, 5]
    with pytest.raises(WorldScanError):
        c.choose(torch.zeros(3), 0.9)


def test_the_first_layer_holds_the_most_important(room, weights):
    _, kept = c.compress(room.gaussians, weights, c.CompressSettings(codebook=0))
    first = c.layers(len(kept), 0.15)[0]
    assert weights[kept[:first]].min() >= weights[kept[first:]].max()


@pytest.mark.parametrize("count", [1, 255, 256, 257, 10_000, 1_000_003])
def test_layers_are_whole_blocks_that_add_up(count):
    sizes = c.layers(count, 0.15)
    assert sum(sizes) == count and min(sizes) > 0
    assert all(size % c.BLOCK == 0 for size in sizes[:-1])


def test_neighbours_in_the_order_are_neighbours_in_space():
    points = torch.rand(4000, 3, generator=torch.Generator().manual_seed(0))
    ordered = points[c.morton(points).argsort()]
    step = (ordered[1:] - ordered[:-1]).norm(dim=1).mean()
    assert step < 0.25 * (points[1:] - points[:-1]).norm(dim=1).mean()


def test_other_files_are_refused():
    with pytest.raises(WorldScanError, match=r"not a \.wsplat"):
        c.decode(b"ply\nformat")
