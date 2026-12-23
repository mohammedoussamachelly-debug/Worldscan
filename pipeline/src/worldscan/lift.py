"""Move features from the images to the Gaussians.

The feature of a Gaussian is the average of the features of the pixels it is seen in,
weighted by how much it contributes to the colour of each pixel. No training is needed.

The weights are those of the renderer. Here they are computed as a list of fragments (one
Gaussian in one pixel), sorted from front to back in each pixel. This needs only PyTorch,
so it runs on any GPU that PyTorch supports, and on the CPU.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import NamedTuple

import torch
from torch import Tensor

from worldscan.cameras import Camera
from worldscan.gaussians import Gaussians
from worldscan.render.reference import MIN_ALPHA, NEAR, project

MAX_CANDIDATES = 12_000_000  # fragments held at once; bounds the memory to about 1 GB


class Fragments(NamedTuple):
    pixel: Tensor  # [F] row * width + column
    gaussian: Tensor  # [F] index of the Gaussian
    weight: Tensor  # [F] part of the pixel's colour that comes from this Gaussian


def _band(
    centres: Tensor, inverse: Tensor, opacities: Tensor, index: Tensor, box: Tensor, width: int
) -> Fragments:
    """Fragments of some rows. Gaussians come sorted from front to back."""
    x0, x1, y0, y1 = box.unbind(1)
    columns, rows = (x1 - x0).clamp_min(0), (y1 - y0).clamp_min(0)
    counts = columns * rows
    owner = torch.repeat_interleave(torch.arange(len(counts), device=counts.device), counts)
    first = counts.cumsum(0) - counts
    place = torch.arange(len(owner), device=counts.device) - first[owner]
    x = x0[owner] + place % columns[owner]
    y = y0[owner] + place // columns[owner]
    dx = x + 0.5 - centres[owner, 0]
    dy = y + 0.5 - centres[owner, 1]
    m = inverse[owner]
    distance = m[:, 0, 0] * dx**2 + 2 * m[:, 0, 1] * dx * dy + m[:, 1, 1] * dy**2
    alpha = opacities[owner] * torch.exp(-0.5 * distance)
    keep = alpha >= MIN_ALPHA
    owner, alpha, pixel = owner[keep], alpha[keep], (y * width + x)[keep]

    # A stable sort keeps the front-to-back order inside each pixel.
    pixel, order = pixel.sort(stable=True)
    owner, alpha = owner[order], alpha[order]
    # Light that passes everything before this fragment, over the whole list, divided by
    # the same quantity at the first fragment of the pixel.
    passing = torch.log1p(-alpha.double().clamp_max(1 - 1e-7))
    before = passing.cumsum(0) - passing
    starts = torch.ones_like(pixel, dtype=torch.bool)
    starts[1:] = pixel[1:] != pixel[:-1]
    group = starts.cumsum(0) - 1
    before = before - before[starts][group]
    return Fragments(pixel, index[owner], alpha * before.exp().to(alpha.dtype))


@torch.no_grad()
def fragments(
    gaussians: Gaussians, camera: Camera, max_candidates: int = MAX_CANDIDATES
) -> Iterator[Fragments]:
    """Contribution of every Gaussian to every pixel, a band of rows at a time."""
    rotation, translation = camera.world_to_camera[:3, :3], camera.world_to_camera[:3, 3]
    depth = (gaussians.means @ rotation.T + translation)[:, 2]
    index = ((depth > NEAR) & (gaussians.opacities >= MIN_ALPHA)).nonzero()[:, 0]
    index = index[depth[index].argsort()]
    seen = gaussians.map(lambda t: t[index])
    centres, covariances, _ = project(seen, camera)

    # Beyond this many standard deviations, alpha is below MIN_ALPHA.
    reach = (2 * (seen.opacities / MIN_ALPHA).log()).clamp_min(0).sqrt()
    extent = reach[:, None] * covariances.diagonal(dim1=1, dim2=2).sqrt()
    size = torch.tensor([camera.width, camera.height], device=centres.device)
    low = (centres - extent - 0.5).ceil().clamp_min(0).minimum(size).long()
    high = ((centres + extent - 0.5).floor() + 1).clamp_min(0).minimum(size).long()
    inside = (high > low).all(1)
    low, high, index, centres = low[inside], high[inside], index[inside], centres[inside]
    inverse, opacities = torch.linalg.inv(covariances[inside]), seen.opacities[inside]
    if not len(index):
        return

    # How many candidate fragments each row has, to cut the image into bands.
    per_row = torch.zeros(camera.height + 1, dtype=torch.float64, device=centres.device)
    columns = (high[:, 0] - low[:, 0]).double()
    per_row.index_add_(0, low[:, 1], columns).index_add_(0, high[:, 1], -columns)
    per_row = per_row.cumsum(0)[:-1].tolist()
    top, total = 0, 0.0
    for row in range(camera.height + 1):
        if row < camera.height and (row == top or total + per_row[row] <= max_candidates):
            total += per_row[row]
            continue
        y0, y1 = low[:, 1].clamp_min(top), high[:, 1].clamp_max(row)
        here = y1 > y0
        box = torch.stack([low[:, 0], high[:, 0], y0, y1], dim=1)[here]
        yield _band(centres[here], inverse[here], opacities[here], index[here], box, camera.width)
        top, total = row, per_row[row] if row < camera.height else 0.0


class View(NamedTuple):
    """An image cut into regions, and the feature of each region."""

    camera: Camera
    regions: Tensor  # [H, W] index of a region, or -1 for "no feature here"
    features: Tensor  # [R, D]


class Lifted(NamedTuple):
    features: Tensor  # [N, D] average feature, not normalised
    weights: Tensor  # [N] total weight; 0 for a Gaussian that no view sees
    best_view: Tensor  # [N] position of the view that shows the Gaussian most


@torch.no_grad()
def lift(gaussians: Gaussians, views: Iterable[View]) -> Lifted:
    """Average the features of the regions that each Gaussian is seen in.

    A Gaussian on which the views disagree gets a short vector.
    """
    count, device = len(gaussians), gaussians.means.device
    sums = None
    weights, most = torch.zeros(count, device=device), torch.zeros(count, device=device)
    best_view = torch.zeros(count, dtype=torch.long, device=device)
    for number, (camera, regions, features) in enumerate(views):
        if sums is None:
            sums = features.new_zeros(count, features.shape[1])
        regions, here = regions.reshape(-1), torch.zeros(count, device=device)
        for pixel, gaussian, weight in fragments(gaussians, camera):
            region = regions[pixel]
            known = region >= 0
            region, gaussian, weight = region[known], gaussian[known], weight[known]
            here.index_add_(0, gaussian, weight)
            # Few different (Gaussian, region) pairs exist, so add up their weights first.
            pairs, inverse = torch.unique(gaussian * len(features) + region, return_inverse=True)
            total = weight.new_zeros(len(pairs)).index_add_(0, inverse, weight)
            for pair, part in zip(pairs.split(1 << 20), total.split(1 << 20), strict=True):
                values = features[pair % len(features)] * part[:, None]
                sums.index_add_(0, pair // len(features), values)
        weights += here
        best_view[here > most] = number
        most = torch.maximum(most, here)
    if sums is None:
        raise ValueError("no views to lift from")
    return Lifted(sums / weights.clamp_min(1e-8)[:, None], weights, best_view)
