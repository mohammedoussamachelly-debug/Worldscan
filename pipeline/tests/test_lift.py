"""Fragment weights against the reference renderer, and lifting on the synthetic room."""

import pytest
import torch

from worldscan import sh
from worldscan.lift import View, fragments, lift
from worldscan.render import render_reference
from worldscan.synthetic import OBJECTS, make_scene


@pytest.fixture(scope="module")
def room():
    return make_scene()


@pytest.mark.parametrize("max_candidates", [10**9, 5000])
def test_weights_rebuild_the_image_of_the_renderer(room, max_candidates):
    camera = room.cameras[3]
    expected = render_reference(room.gaussians, camera)
    directions = torch.nn.functional.normalize(room.gaussians.means - camera.centre, dim=-1)
    colours = sh.to_rgb(room.gaussians.sh, directions)
    rgb, alpha = torch.zeros(camera.height * camera.width, 3), torch.zeros(48 * 64)
    bands = list(fragments(room.gaussians, camera, max_candidates))
    assert (len(bands) > 1) == (max_candidates == 5000)
    for pixel, gaussian, weight in bands:
        rgb.index_add_(0, pixel, weight[:, None] * colours[gaussian])
        alpha.index_add_(0, pixel, weight)
    torch.testing.assert_close(rgb.reshape(48, 64, 3), expected.rgb, atol=2e-5, rtol=0)
    torch.testing.assert_close(alpha.reshape(48, 64), expected.alpha, atol=2e-5, rtol=0)


def label_image(room, camera) -> torch.Tensor:
    """Which object covers each pixel: 0 for the room itself, then 1, 2, 3."""
    votes = torch.zeros(camera.height * camera.width, len(OBJECTS) + 1)
    for pixel, gaussian, weight in fragments(room.gaussians, camera):
        votes.index_put_((pixel, room.labels[gaussian] + 1), weight, accumulate=True)
    return votes.argmax(1).reshape(camera.height, camera.width)


def test_lifted_features_recover_the_objects(room):
    features = torch.eye(len(OBJECTS) + 1)
    views = [View(c, label_image(room, c), features) for c in room.cameras]
    lifted, weights, _ = lift(room.gaussians, views)
    seen = weights > 0.5
    assert seen.float().mean() > 0.6
    correct = lifted[seen].argmax(1) == room.labels[seen] + 1
    assert correct.float().mean() > 0.93


def test_pixels_without_a_region_are_ignored(room):
    camera = room.cameras[0]
    regions = torch.full((camera.height, camera.width), -1)
    lifted, weights, _ = lift(room.gaussians, [View(camera, regions, torch.ones(1, 2))])
    assert weights.max() == 0 and lifted.abs().max() == 0


def test_a_gaussian_gets_the_weighted_average_of_what_it_covers(room):
    camera = room.cameras[0]
    regions = (torch.arange(camera.width) >= camera.width // 2).long().repeat(camera.height, 1)
    lifted, weights, _ = lift(room.gaussians, [View(camera, regions, torch.eye(2))])
    torch.testing.assert_close(lifted.sum(1), (weights > 0).float(), atol=1e-4, rtol=0)


def test_the_best_view_of_a_gaussian_is_the_one_that_shows_it_most(room):
    cameras = room.cameras[:5]
    regions = torch.zeros(48, 64, dtype=torch.long)
    seen = torch.stack(
        [lift(room.gaussians, [View(c, regions, torch.ones(1, 1))]).weights for c in cameras]
    )
    together = lift(room.gaussians, [View(c, regions, torch.ones(1, 1)) for c in cameras])
    assert torch.equal(together.best_view, seen.argmax(0))
