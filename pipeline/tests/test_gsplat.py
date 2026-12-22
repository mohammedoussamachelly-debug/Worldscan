"""gsplat against the reference renderer. Skipped without a GPU: the Colab notebook runs it."""

from dataclasses import replace

import pytest
import torch

from worldscan.render import render_reference
from worldscan.render.gsplat_backend import gsplat_available, render_gsplat
from worldscan.synthetic import make_scene

pytestmark = pytest.mark.skipif(not gsplat_available(), reason="needs an NVIDIA GPU and gsplat")


def test_both_renderers_give_the_same_images():
    scene = make_scene(count=1200, views=6, width=128, height=96)
    gaussians = scene.gaussians.map(lambda t: t.cuda())
    differences = []
    with torch.no_grad():
        for camera in scene.cameras:
            fast = render_gsplat(gaussians, camera.to("cuda"))
            slow = render_reference(gaussians, camera.to("cuda"))
            differences.append((fast.rgb - slow.rgb).abs().mean().item())
    print("mean absolute difference per view:", [round(d, 5) for d in differences])
    assert max(differences) < 1 / 255


def test_training_adds_gaussians_up_to_the_cap_and_resumes(tmp_path):
    from worldscan import train
    from worldscan.dataset import Dataset

    scene = make_scene(count=600, views=16, width=96, height=72)
    with torch.no_grad():
        images = [render_reference(scene.gaussians, c).rgb.clamp(0, 1) for c in scene.cameras]
    data = Dataset(scene.cameras, [(i * 255).round().byte() for i in images],
                   scene.gaussians.means, torch.full((600, 3), 0.5))  # fmt: skip
    settings = replace(train.PRESETS["small"], steps=1000, max_gaussians=650)
    trainer = train.Trainer(data, settings, "cuda", use_gsplat=True)
    before = train.quick_psnr(trainer, 0)
    for _ in range(900):
        trainer.train_step()
    assert len(trainer.gaussians()) == 650
    assert train.quick_psnr(trainer, 0) > before + 3
    train.save_checkpoint(tmp_path / "c.pt", trainer)
    resumed = train.Trainer(data, settings, "cuda", use_gsplat=True)
    resumed.restore(torch.load(tmp_path / "c.pt", map_location="cuda", weights_only=True))
    assert len(resumed.gaussians()) == 650
    resumed.train_step()
