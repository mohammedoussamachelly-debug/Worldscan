"""Find what a text describes: which Gaussians, how many objects, and from where to look."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from torch import Tensor

from worldscan import index as indexes
from worldscan.cameras import Camera
from worldscan.dataset import read_cameras
from worldscan.errors import WorldScanError
from worldscan.gaussians import Gaussians
from worldscan.index import Index
from worldscan.ply import read_ply
from worldscan.render.reference import NEAR
from worldscan.scene_folder import SceneFolder


@dataclass(frozen=True)
class SearchSettings:
    # Chosen on the calibration queries of benchmarks/search.py.
    presence: float = 0.054  # confidence from which the object is said to be in the scene
    share: float = 0.6  # a Gaussian belongs to the answer from this part of the confidence
    best: int = 200  # number of Gaussians that decide the confidence
    min_opacity: float = 0.1
    cell: float = 0.02  # size of the grid cells, relative to the scene
    min_share: float = 0.15  # smallest object kept, relative to the best one
    max_objects: int = 5


@dataclass(frozen=True)
class Match:
    score: float
    gaussians: Tensor  # indices
    centre: Tensor
    low: Tensor
    high: Tensor


UNSEEN = -1.0


def similarity(index: Index, text: Tensor) -> Tensor:
    """Score [N]: how much better the text fits a Gaussian than it fits the scene in general.

    CLIP gives every text a similarity well above zero with every image, and more to some
    texts than to others. Subtracting the average of the scene removes that.
    """
    found = index.features @ (text @ index.basis)
    seen = index.features.abs().sum(1) > 0
    return torch.where(seen, found - found[seen].mean(), UNSEEN)


def confidence(gaussians: Gaussians, scores: Tensor, settings: SearchSettings) -> float:
    """How sure it is that the object exists: the average score of its best Gaussians."""
    solid = scores[gaussians.opacities >= settings.min_opacity]
    return solid.topk(min(settings.best, len(solid))).values.mean().item() if len(solid) else 0.0


def scene_size(means: Tensor) -> float:
    """Half the diagonal of the box around the middle 90% of the Gaussians."""
    sample = means[torch.linspace(0, len(means) - 1, min(len(means), 100_000)).long()]
    low, high = (torch.quantile(sample, q, dim=0) for q in (0.05, 0.95))
    return (high - low).norm().item() / 2


def clusters(points: Tensor, cell: float) -> Tensor:
    """Group [N] of each point: points in the same or in touching grid cells go together."""
    cells, owner = np.unique(
        np.floor(points.cpu().numpy() / cell).astype(np.int64), axis=0, return_inverse=True
    )
    place = {tuple(c): i for i, c in enumerate(cells.tolist())}
    steps = [(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)]
    links = [
        (i, j)
        for (x, y, z), i in place.items()
        for dx, dy, dz in steps
        if (j := place.get((x + dx, y + dy, z + dz))) is not None
    ]
    rows, columns = np.array(links).T
    graph = coo_array((np.ones(len(rows)), (rows, columns)), shape=(len(cells), len(cells)))
    return torch.from_numpy(connected_components(graph, directed=False)[1][owner.reshape(-1)])


def find(gaussians: Gaussians, scores: Tensor, settings: SearchSettings) -> list[Match]:
    """Separate objects, best first. Empty when the object is not in the scene."""
    sure = confidence(gaussians, scores, settings)
    if sure < settings.presence:
        return []
    threshold = settings.share * sure
    chosen = (scores >= threshold) & (gaussians.opacities >= settings.min_opacity)
    chosen = chosen.nonzero()[:, 0]
    means = gaussians.means[chosen]
    group = clusters(means, settings.cell * scene_size(gaussians.means)).to(chosen.device)
    mass = torch.zeros(int(group.max()) + 1, device=chosen.device)
    mass.index_add_(0, group, scores[chosen] - threshold)
    matches = []
    for g in mass.argsort(descending=True)[: settings.max_objects].tolist():
        if mass[g] < settings.min_share * mass.max():
            break
        members = group == g
        points = means[members]
        low, high = (torch.quantile(points[:1_000_000], q, dim=0) for q in (0.05, 0.95))
        # Look at the part that fits best. The middle of the box can be beside the object.
        best = scores[chosen[members]].topk(min(settings.best, len(points)))
        centre = points[best.indices].median(dim=0).values
        matches.append(Match(best.values.mean().item(), chosen[members], centre, low, high))
    return sorted(matches, key=lambda m: -m.score)


def best_camera(index: Index, match: Match, cameras: list[Camera]) -> int:
    """The camera of the video that shows the object best.

    Each Gaussian votes for the camera that shows it most, which favours cameras that are
    close and not blocked. Cameras that cut off part of the object lose votes.
    """
    votes = torch.bincount(index.best_camera[match.gaussians].cpu(), minlength=len(cameras))
    corners = torch.cartesian_prod(*torch.stack([match.low, match.high], dim=1)).cpu()

    def value(number: int) -> float:
        camera = cameras[number]
        matrix = camera.world_to_camera
        x, y, z = (corners @ matrix[:3, :3].T + matrix[:3, 3]).unbind(1)
        if z.min() <= NEAR:
            return 0.0
        u, v = camera.fx * x / z + camera.cx, camera.fy * y / z + camera.cy
        width = (u.clamp(0, camera.width).aminmax(), u.aminmax())
        height = (v.clamp(0, camera.height).aminmax(), v.aminmax())
        inside = [(s.max - s.min) / (w.max - w.min).clamp_min(1e-6) for s, w in (width, height)]
        return (votes[number] * inside[0] * inside[1]).item()

    voted = votes.nonzero()[:, 0].tolist()
    best = max(voted, key=value)
    return best if value(best) > 0 else int(votes.argmax())


@dataclass(frozen=True)
class Answer:
    confidence: float
    matches: list[Match]  # empty when the object is not in the scene
    cameras: list[int]  # for each match, the camera of the video to look from


class Searcher:
    """A scene kept in memory, ready for many searches."""

    def __init__(self, scene: SceneFolder, settings: SearchSettings | None = None, clip=None):
        from worldscan.regions import Clip

        self.settings = settings or SearchSettings()
        self.gaussians = read_ply(scene.require(scene.ply, "train"))
        self.index = indexes.load(scene.require(scene.index, "index"))
        if len(self.index.features) != len(self.gaussians):
            raise WorldScanError("The index was made for another scene.ply. Run it again.")
        # In the order of cameras.json, which is how the viewer numbers them.
        self.cameras = read_cameras(scene.dataset)
        self.clip = clip or Clip("cpu")

    @torch.no_grad()
    def search(self, text: str) -> Answer:
        scores = similarity(self.index, self.clip.texts([text])[0])
        sure = confidence(self.gaussians, scores, self.settings)
        matches = find(self.gaussians, scores, self.settings)
        return Answer(sure, matches, [best_camera(self.index, m, self.cameras) for m in matches])
