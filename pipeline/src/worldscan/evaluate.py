"""Compare renders with the held-out images: every 8th one, never seen in training."""

from __future__ import annotations

from statistics import fmean

import torch

from worldscan import dataset as datasets
from worldscan import metrics
from worldscan.errors import WorldScanError
from worldscan.ply import read_ply
from worldscan.render import render_reference
from worldscan.render.gsplat_backend import gsplat_available, render_gsplat
from worldscan.scene_folder import SceneFolder, write_json
from worldscan.train import shrink_dataset


@torch.no_grad()
def run(scene: SceneFolder, *, with_lpips: bool = True) -> dict:
    """Measure the exported .ply itself, so the numbers describe the file that is shared."""
    gaussians = read_ply(scene.require(scene.ply, "train"))
    training = scene.manifest()["steps"].get("train")
    if training is None:
        raise WorldScanError("manifest.json does not describe the training of this scene.")
    data = shrink_dataset(datasets.load(scene.dataset), training["settings"]["max_side"])

    use_gsplat = gsplat_available()
    device = "cuda" if use_gsplat else "cpu"
    render = render_gsplat if use_gsplat else render_reference
    gaussians = gaussians.map(lambda t: t.to(device))
    images = []
    for index in data.test_indices:
        target = data.images[index].to(device).float() / 255
        output = render(gaussians, data.cameras[index].to(device)).rgb.clamp(0, 1)
        output = (output * 255).round() / 255  # as if saved to an 8-bit image
        row = {
            "image": data.cameras[index].name,
            "psnr": metrics.psnr(output, target),
            "ssim": metrics.ssim(output, target).item(),
        }
        if with_lpips:
            row["lpips_vgg"] = metrics.lpips_vgg(output, target)
        images.append(row)

    names = [key for key in images[0] if key != "image"]
    result = {
        **{name: round(fmean(row[name] for row in images), 4) for name in names},
        "test_images": len(images),
        "resolution": [data.cameras[0].width, data.cameras[0].height],
        "gaussians": len(gaussians),
        "training_seconds": training["training_seconds"],
        "ply_megabytes": round(scene.ply.stat().st_size / 1e6, 1),
    }
    write_json(scene.root / "metrics.json", {**result, "per_image": images})
    scene.record("evaluate", **result)
    return result
