"""Search on the synthetic room, with made-up features instead of the large models."""

import pytest
import torch

from worldscan import index as indexes
from worldscan.index import Index
from worldscan.lift import View, lift
from worldscan.search import SearchSettings, best_camera, clusters, find, similarity
from worldscan.synthetic import OBJECTS, make_scene

NEUTRAL, WALL = 3, 4  # after the three objects
SETTINGS = SearchSettings(cell=0.08)


@pytest.fixture(scope="module")
def room():
    return make_scene()


@pytest.fixture(scope="module")
def index(room) -> Index:
    labels = torch.where(room.labels < 0, WALL, room.labels)
    regions = torch.zeros(48, 64, dtype=torch.long)
    views = [View(c, regions, torch.ones(1, 1)) for c in room.cameras]
    best = lift(room.gaussians, views).best_view
    return Index(torch.eye(5)[labels], torch.eye(5), best)


@pytest.mark.parametrize("target", range(3))
def test_each_object_is_found_in_its_place(room, index, target):
    scores = similarity(index, torch.eye(5)[target])
    [match] = find(room.gaussians, scores, SETTINGS)
    assert (room.labels[match.gaussians] == target).all()
    assert (match.centre - torch.tensor(OBJECTS[target].centre)).abs().max() < 0.1
    camera = room.cameras[best_camera(index, match, room.cameras)]
    x, y, z = camera.world_to_camera[:3, :3] @ match.centre + camera.world_to_camera[:3, 3]
    assert z > 0
    assert 0 < camera.fx * x / z + camera.cx < camera.width
    assert 0 < camera.fy * y / z + camera.cy < camera.height


def test_a_text_that_matches_nothing_finds_nothing(room, index):
    absent = torch.nn.functional.normalize(torch.eye(5)[NEUTRAL] + 0.02, dim=0)
    scores = similarity(index, absent)
    assert find(room.gaussians, scores, SETTINGS) == []


def test_two_objects_of_a_kind_are_two_matches(room, index):
    scores = ((room.labels == 0) | (room.labels == 2)).float()
    matches = find(room.gaussians, scores, SETTINGS)
    assert [len(set(room.labels[m.gaussians].tolist())) for m in matches] == [1, 1]


def test_unseen_gaussians_never_match_and_do_not_change_the_average():
    index = Index(torch.eye(5)[[0, 1]], torch.eye(5), torch.zeros(2))
    index.features[1] = 0
    assert similarity(index, torch.eye(5)[0]).tolist() == [0.0, -1.0]


def test_points_far_apart_are_not_one_cluster():
    points = torch.tensor([[0.0, 0, 0], [0.05, 0, 0], [0.12, 0, 0], [1.0, 0, 0]])
    a, b, c, d = clusters(points, 0.1).tolist()
    assert a == b == c != d


def test_compression_keeps_similarities_and_the_index_survives_saving(tmp_path):
    rng = torch.Generator().manual_seed(0)
    features = torch.randn(300, 4, generator=rng) @ torch.randn(4, 32, generator=rng)
    features = torch.nn.functional.normalize(features, dim=1)
    basis = indexes.compress(features, 4)
    torch.testing.assert_close(basis.T @ basis, torch.eye(4), atol=1e-5, rtol=0)
    small = features @ basis
    torch.testing.assert_close(small @ small.T, features @ features.T, atol=1e-5, rtol=0)
    indexes.save(tmp_path / "index.npz", Index(small, basis, torch.arange(300)))
    loaded = indexes.load(tmp_path / "index.npz")
    torch.testing.assert_close(loaded.features, small, atol=1e-3, rtol=0)
    assert torch.equal(loaded.best_camera, torch.arange(300))
