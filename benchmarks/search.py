"""Measure text search on labelled images that were not used to build the index.

python benchmarks/search.py scenes/myroom private/labels/myroom.json --name myroom

Labels are boxes around the objects in held-out images. Queries come in two groups. The
"calibration" group chooses the settings; the "test" group gives the published numbers.

Localisation: the point of the image with the highest score is inside a box of the object.
Answers: the centre of the first match is inside a box in most images that show the object.
Presence: an object that is in the scene is found, one that is not gives no answer. The
threshold is the one that makes the fewest mistakes on the calibration group.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import torch

from worldscan import dataset as datasets
from worldscan import index as indexes
from worldscan import search
from worldscan.lift import fragments
from worldscan.ply import read_ply
from worldscan.regions import Clip
from worldscan.scene_folder import SceneFolder, software_versions, write_json
from worldscan.train import hardware


def interval(hits: int, total: int) -> list[float]:
    """95% confidence interval of a proportion (Wilson)."""
    z = 1.96
    centre = (hits + z * z / 2) / (total + z * z)
    half = z / (total + z * z) * math.sqrt(hits * (total - hits) / total + z * z / 4)
    return [round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)]


def proportion(values: list[bool]) -> dict:
    hits, total = sum(values), len(values)
    return {
        "hits": hits,
        "total": total,
        "value": round(hits / total, 3),
        "interval": interval(hits, total),
    }


@torch.no_grad()
def localise(gaussians, cameras, labels: dict, scores: dict, device: str) -> dict[str, list[bool]]:
    """For each query, whether each held-out image that shows it is answered well."""
    hits: dict[str, list[bool]] = {}
    for full in cameras:
        boxes = {q: b for q, b in labels.get(full.name, {}).items() if q in scores}
        if not boxes:
            continue
        camera = full.resized(378)
        # Shifted so that a pixel where nothing is seen has the lowest score.
        table = torch.stack([(scores[q] + 0.5).clamp_min(0) for q in boxes], dim=1)
        image = torch.zeros(camera.height * camera.width, len(boxes), device=device)
        for part in fragments(gaussians, camera.to(device), 4_000_000):
            image.index_add_(0, part.pixel, part.weight[:, None] * table[part.gaussian])
        image = image.T.reshape(len(boxes), 1, camera.height, camera.width)
        image = torch.nn.functional.avg_pool2d(image, 5, 1, 2)  # one pixel alone is noise
        places = image.flatten(1).argmax(1).tolist()
        for (query, rectangles), place in zip(boxes.items(), places, strict=True):
            y, x = (v * full.width / camera.width for v in divmod(place, camera.width))
            inside = any(x0 <= x < x1 and y0 <= y < y1 for x0, y0, x1, y1 in rectangles)
            hits.setdefault(query, []).append(inside)
    return hits


def best_threshold(present: list[float], absent: list[float]) -> float:
    """Fewest mistakes. In the middle of the gap between two confidences."""
    values = sorted(present + absent)
    middles = [(a + b) / 2 for a, b in pairwise(values)]
    return min(middles, key=lambda t: sum(p < t for p in present) + sum(a >= t for a in absent))


def points_at(centre: torch.Tensor, cameras, labels: dict, query: str) -> bool:
    """Whether a 3D point falls inside a box of the object in most images that show it."""
    good = total = 0
    for camera in cameras:
        boxes = labels.get(camera.name, {}).get(query)
        if not boxes:
            continue
        matrix = camera.world_to_camera
        x, y, z = (matrix[:3, :3] @ centre.cpu() + matrix[:3, 3]).tolist()
        u, v = camera.fx * x / z + camera.cx, camera.fy * y / z + camera.cy
        total += 1
        good += z > 0 and any(x0 <= u <= x1 and y0 <= v <= y1 for x0, y0, x1, y1 in boxes)
    return good > total / 2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--index", type=Path, help="default: index.npz of the scene")
    parser.add_argument("--test", action="store_true", help="also run the test queries")
    parser.add_argument("--name", help="write results/NAME-search.json")
    options = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    scene = SceneFolder(options.scene)
    labels = json.loads(options.labels.read_text(encoding="utf-8"))
    gaussians = read_ply(scene.ply).map(lambda t: t.to(device))
    index = indexes.load(options.index or scene.index)
    index = indexes.Index(*(t.to(device) for t in (index.features, index.basis, index.best_camera)))
    data = datasets.load(scene.dataset)
    cameras = [data.cameras[i] for i in data.test_indices]
    clip = Clip(device)
    settings, report = search.SearchSettings(), {}
    for group in ("calibration", "test") if options.name or options.test else ("calibration",):
        present, absent = labels[group]["present"], labels[group]["absent"]
        texts = clip.texts(present + absent)
        scores = {
            q: search.similarity(index, t) for q, t in zip(present + absent, texts, strict=True)
        }
        sure = {q: search.confidence(gaussians, s, settings) for q, s in scores.items()}
        if group == "calibration":
            threshold = best_threshold([sure[q] for q in present], [sure[q] for q in absent])
        shown = {q: scores[q] for q in present}
        hits = localise(gaussians, cameras, labels["images"], shown, device)
        first = {
            q: search.find(gaussians, s, replace(settings, presence=-1))[0]
            for q, s in shown.items()
        }
        answers = {q: points_at(m.centre, cameras, labels["images"], q) for q, m in first.items()}
        report[group] = {
            "localisation": proportion([hit for row in hits.values() for hit in row]),
            "answers": proportion(list(answers.values())),
            "present_found": proportion([sure[q] >= threshold for q in present]),
            "absent_refused": proportion([sure[q] < threshold for q in absent]),
            "threshold": round(threshold, 4),
            "per_query": {q: [sum(row), len(row), answers[q]] for q, row in hits.items()},
            "confidence_present": {q: round(sure[q], 4) for q in present},
            "confidence_absent": {q: round(sure[q], 4) for q in absent},
        }
        print(group, json.dumps(report[group]))
    if options.name:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        write_json(
            Path(__file__).parent / "results" / f"{options.name}-search.json",
            {
                "scene": options.name, "commit": commit, "hardware": hardware(device),
                "versions": software_versions(), "index": scene.manifest()["steps"]["index"],
                **report,
            },
        )  # fmt: skip


if __name__ == "__main__":
    main()
