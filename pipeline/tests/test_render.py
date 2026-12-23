"""The reference renderer against hand-derived values, and the synthetic scene."""

import math

import torch

from worldscan import sh
from worldscan.cameras import Camera
from worldscan.gaussians import Gaussians, quats_to_rotations
from worldscan.render import render_reference
from worldscan.render.reference import MIN_ALPHA, PIXEL_BLUR, project
from worldscan.synthetic import OBJECTS, make_scene

F64 = torch.float64


def camera(size: int = 64, focal: float = 50.0) -> Camera:
    return Camera(torch.eye(4, dtype=F64), focal, focal, size / 2, size / 2, size, size)


def blobs(means, colours, scale=0.4, opacity=0.8) -> Gaussians:
    n = len(means)
    return Gaussians(
        means=torch.tensor(means, dtype=F64),
        quats=torch.tensor([[1.0, 0, 0, 0]], dtype=F64).repeat(n, 1),
        log_scales=torch.full((n, 3), math.log(scale), dtype=F64),
        logit_opacities=torch.full((n,), math.log(opacity / (1 - opacity)), dtype=F64),
        sh=sh.from_rgb(torch.tensor(colours, dtype=F64))[:, None],
    )


def test_single_gaussian_matches_the_formula():
    rgb, alpha = render_reference(blobs([[0.0, 0, 4]], [[1.0, 0.5, 0.25]]), camera())
    x = torch.arange(64, dtype=F64) + 0.5 - 32
    variance = (50 * 0.4 / 4) ** 2 + PIXEL_BLUR
    expected = 0.8 * torch.exp(-(x[None] ** 2 + x[:, None] ** 2) / (2 * variance))
    expected[expected < MIN_ALPHA] = 0
    torch.testing.assert_close(alpha, expected)
    torch.testing.assert_close(rgb, expected[..., None] * torch.tensor([1.0, 0.5, 0.25], dtype=F64))


def test_near_gaussian_hides_far_one_whatever_the_order():
    far, near = [0.0, 0, 8], [0.0, 0, 4]
    green, red = [0.0, 1, 0], [1.0, 0, 0]
    a = render_reference(blobs([far, near], [green, red]), camera()).rgb
    b = render_reference(blobs([near, far], [red, green]), camera()).rgb
    torch.testing.assert_close(a, b)
    centre = a[32, 32]
    assert abs(centre[0] - 0.8) < 0.01 and abs(centre[1] - 0.16) < 0.01


def test_gaussians_behind_the_camera_are_ignored():
    alpha = render_reference(blobs([[0.0, 0, -4]], [[1.0, 1, 1]]), camera()).alpha
    assert alpha.max() == 0


def test_gaussian_beside_the_camera_does_not_flood_the_image():
    beside = blobs([[0.5, 0.0, 0.02]], [[1.0, 1, 1]], scale=0.01)
    assert render_reference(beside, camera()).alpha.max() == 0


def test_background_fills_empty_pixels():
    white = torch.ones(3, dtype=F64)
    rgb, _ = render_reference(blobs([[0.0, 0, 4]], [[0.0, 0, 0]]), camera(), white)
    torch.testing.assert_close(rgb[0, 0], white)


def test_projected_covariance_matches_sampling():
    gaussians = Gaussians(
        means=torch.tensor([[0.5, -0.3, 5.0]], dtype=F64),
        quats=torch.tensor([[0.9, 0.2, -0.3, 0.4]], dtype=F64),
        log_scales=torch.tensor([[0.10, 0.03, 0.06]], dtype=F64).log(),
        logit_opacities=torch.zeros(1, dtype=F64),
        sh=torch.zeros(1, 1, 3, dtype=F64),
    )
    rng = torch.Generator().manual_seed(0)
    samples = torch.randn(200_000, 3, dtype=F64, generator=rng) * gaussians.scales
    samples = samples @ quats_to_rotations(gaussians.quats)[0].T + gaussians.means
    pixels = 50 * samples[:, :2] / samples[:, 2:] + 32
    centre, covariance, _ = project(gaussians, camera())
    measured = torch.cov(pixels.T) + PIXEL_BLUR * torch.eye(2, dtype=F64)
    torch.testing.assert_close(covariance[0], measured, rtol=0.02, atol=0.01)
    torch.testing.assert_close(centre[0], pixels.mean(0), rtol=0, atol=0.02)


def test_gradients_match_finite_differences():
    base = blobs([[0.1, -0.2, 4], [-0.2, 0.1, 5]], [[0.7, 0.3, 0.2], [0.2, 0.6, 0.4]])
    cam = camera(16, 12.0)
    target = torch.rand(16, 16, 3, dtype=F64, generator=torch.Generator().manual_seed(1))

    def loss(*tensors):
        # Opacity is high and the image small, so no pixel is near the cut-off.
        return (render_reference(Gaussians(*tensors), cam).rgb * target).sum()

    values = [t.clone() for t in vars(base).values()]
    values[2] += 1.0
    inputs = tuple(t.requires_grad_() for t in values)
    assert torch.autograd.gradcheck(loss, inputs, atol=1e-5, rtol=1e-3)


def test_synthetic_scene_is_deterministic_and_visible():
    a, b = make_scene(), make_scene()
    assert torch.equal(a.gaussians.means, b.gaussians.means)
    assert set(a.labels.tolist()) == {-1, *range(len(OBJECTS))}
    images = [render_reference(a.gaussians, c) for c in a.cameras]
    assert min(i.alpha.mean().item() for i in images) > 0.8
    assert min(i.rgb.std().item() for i in images) > 0.05
