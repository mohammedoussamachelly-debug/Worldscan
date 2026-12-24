"""What each compression technique brings, and the whole size/quality curve.

    python benchmarks/compression.py scenes/myroom-exhaustive --name myroom

Every row is measured on the test images, which training and pruning never see. The images
are drawn by our own renderer, so the numbers differ a little from those of gsplat.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from worldscan import compress as c
from worldscan import dataset, sh
from worldscan.lift import fragments
from worldscan.metrics import psnr, ssim
from worldscan.ply import read_ply
from worldscan.scene_folder import SceneFolder
from worldscan.train import shrink_dataset

TECHNIQUES = ("prune", "order", "quantise", "codebook", "gzip")


@torch.no_grad()
def render(gaussians, camera):
    camera = camera.to(gaussians.means.device)
    directions = torch.nn.functional.normalize(gaussians.means - camera.centre, dim=-1)
    colours = sh.to_rgb(gaussians.sh, directions)
    image = torch.zeros(camera.width * camera.height, 3, device=colours.device)
    for part in fragments(gaussians, camera):
        image.index_add_(0, part.pixel, part.weight[:, None] * colours[part.gaussian])
    return image.reshape(camera.height, camera.width, 3).clamp(0, 1)


def build(gaussians, weights, use: set[str], settings):
    """Size in bytes and the Gaussians that come back, with only some of the techniques."""
    device = gaussians.means.device
    kept = torch.arange(len(gaussians), device=device)
    if "prune" in use:
        kept = c.choose(weights, settings.keep_weight).sort().values
    if "order" in use:
        kept = kept[c.morton(gaussians.means[kept]).argsort()]
    chosen = gaussians.map(lambda t: t[kept])
    parts, back = [], {}

    def blocks(name, values, levels, kind):
        whole, limits = c._to_blocks(values.cpu().numpy(), levels)
        parts.extend([c._planes(limits, "<f4"), c._planes(whole, kind)])
        back[name] = torch.from_numpy(c._from_blocks(whole, limits, levels)).float().to(device)

    detail = chosen.sh[:, 1:].flatten(1)
    if "quantise" in use:
        blocks("means", chosen.means, 65535, "<u2")
        blocks("log_scales", chosen.log_scales, 255, "u1")
        blocks("base", chosen.sh[:, 0], 255, "u1")
        opacity = (chosen.opacities * 255).round().cpu().numpy()
        parts.append(c._planes(opacity, "u1"))
        level = (torch.from_numpy(opacity).to(device) / 255).clamp(1e-6, 1 - 1e-6)
        back["logit_opacities"] = level.logit()
        packed = c.pack_rotations(chosen.quats.cpu().numpy())
        parts.append(c._planes(packed, "<u4"))
        back["quats"] = torch.from_numpy(c.unpack_rotations(packed)).to(device)
    else:
        back = {"means": chosen.means, "log_scales": chosen.log_scales, "base": chosen.sh[:, 0],
                "logit_opacities": chosen.logit_opacities, "quats": chosen.quats}  # fmt: skip
        parts.extend(c._planes(v.cpu().numpy(), "<f4") for v in back.values())
    if "codebook" in use:
        entries, member = c.codebook(detail, weights[kept], settings)
        parts.append(c._planes(member.cpu().numpy(), "<u2"))
        if "quantise" in use:
            limit = np.quantile(entries.abs().cpu().numpy(), 0.9995)
            whole = (entries / limit * 127).round().clamp(-127, 127)
            parts.append(c._planes(whole.cpu().numpy(), "i1"))
            entries = whole / 127 * limit
        else:
            parts.append(c._planes(entries.cpu().numpy(), "<f4"))
        detail = entries[member].float()
    elif "quantise" in use:
        blocks("detail", detail, 255, "u1")
        detail = back.pop("detail")
    else:
        parts.append(c._planes(detail.cpu().numpy(), "<f4"))
    data = b"".join(parts)
    size = len(gzip.compress(data, 6)) if "gzip" in use else len(data)
    colour = torch.cat([back.pop("base")[:, None], detail.reshape(len(kept), -1, 3)], dim=1)
    return size, replace(chosen, sh=colour, **back)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--out", type=Path, default=Path("benchmarks/results"))
    parser.add_argument("--max-side", type=int, default=1600, help="as in training")
    parser.add_argument("--images", type=int, help="use this many test images, evenly spread")
    args = parser.parse_args()
    scene = SceneFolder(args.scene)
    gaussians = read_ply(scene.ply).map(lambda t: t.cuda())
    data = shrink_dataset(dataset.load(scene.dataset), args.max_side)
    settings = c.CompressSettings()
    start = time.perf_counter()
    weights = c.importance(
        gaussians, [data.cameras[i].resized(settings.max_side) for i in data.train_indices]
    )
    step = max(1, len(data.test_indices) // (args.images or len(data.test_indices)))
    shown_images = data.test_indices[::step]
    print(f"importance: {time.perf_counter() - start:.0f} s", flush=True)

    def measure(shown) -> dict:
        images = [
            (render(shown, data.cameras[i]), data.images[i].cuda().float() / 255)
            for i in shown_images
        ]
        return {
            "gaussians": len(shown),
            "psnr": round(fmean(psnr(a, b) for a, b in images), 3),
            "ssim": round(fmean(ssim(a, b).item() for a, b in images), 4),
        }

    def row(label: str, size: int, shown) -> dict:
        result = {"label": label, "bytes": size, **measure(shown)}
        print(result, flush=True)
        return result

    everything = set(TECHNIQUES)
    ablation = [row("none", *build(gaussians, weights, set(), settings))]
    for name in TECHNIQUES:
        ablation.append(row(f"only {name}", *build(gaussians, weights, {name}, settings)))
    for name in TECHNIQUES:
        ablation.append(
            row(f"without {name}", *build(gaussians, weights, everything - {name}, settings))
        )
    ablation.append(row("all", *build(gaussians, weights, everything, settings)))
    # What a visitor sees after each part of the file has arrived.
    file, _ = c.compress(gaussians, weights, settings)
    header = json.loads(file[12 : 12 + int.from_bytes(file[8:12], "little")])
    decoded = c.decode(file)
    arrived = len(file) - sum(layer["bytes"] for layer in header["layers"])
    loading, count = [], 0
    for layer in header["layers"]:
        arrived, count = arrived + layer["bytes"], count + layer["count"]
        part = decoded.map(lambda t, end=count: t[:end].cuda())
        loading.append(row(f"{count} loaded", arrived, part))
    curve = []
    for keep in (0.9999, 0.999, 0.995, 0.99, 0.97, 0.95):
        file, _ = c.compress(gaussians, weights, replace(settings, keep_weight=keep))
        curve.append(row(f"{keep}", len(file), c.decode(file).map(lambda t: t.cuda())))
    result = {
        "scene": args.name,
        "gpu": torch.cuda.get_device_name(),
        "settings": asdict(settings),
        "ply_bytes": scene.ply.stat().st_size,
        "test_images": len(shown_images),
        "ablation": ablation,
        "loading": loading,
        "curve": curve,
    }
    out = args.out / f"{args.name}-compression.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
