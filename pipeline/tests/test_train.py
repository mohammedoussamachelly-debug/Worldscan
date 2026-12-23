import copy
from dataclasses import replace

import pytest
import torch

from worldscan import dataset, evaluate, metrics, train
from worldscan.dataset import Dataset
from worldscan.errors import WorldScanError
from worldscan.ply import read_ply
from worldscan.render import render_reference
from worldscan.scene_folder import SceneFolder
from worldscan.synthetic import make_scene
from worldscan.train import PRESETS, Trainer, TrainSettings, shrink_dataset

SETTINGS = TrainSettings(
    steps=60, sh_degree=1, sh_every=30, checkpoint_every=20, initial_scale=0.6,
    lr_means=2e-3, lr_scales=2e-2, lr_sh0=2e-2,
)  # fmt: skip


@pytest.fixture(scope="module")
def data() -> Dataset:
    """Photos of the synthetic room, with a noisy point cloud as COLMAP would give."""
    scene = make_scene(count=600, views=16, width=48, height=36)
    rng = torch.Generator().manual_seed(1)
    with torch.no_grad():
        images = [render_reference(scene.gaussians, c).rgb.clamp(0, 1) for c in scene.cameras]
    points = scene.gaussians.means + 0.02 * torch.randn(600, 3, generator=rng)
    return Dataset(
        scene.cameras, [(i * 255).round().byte() for i in images], points, torch.full((600, 3), 0.5)
    )


def held_out_psnr(trainer: Trainer) -> float:
    scores = [train.quick_psnr(trainer, i) for i in trainer.data.test_indices]
    return sum(scores) / len(scores)


def test_training_improves_images_it_never_saw(data):
    trainer = Trainer(data, SETTINGS, "cpu", use_gsplat=False)
    before = held_out_psnr(trainer)
    for _ in range(SETTINGS.steps):
        trainer.train_step()
    after = held_out_psnr(trainer)
    print(f"held-out PSNR: {before:.1f} -> {after:.1f} dB")
    assert after > before + 5


def test_test_images_are_never_used(data):
    trainer = Trainer(data, SETTINGS, "cpu", use_gsplat=False)
    seen = {trainer._next_view() for _ in range(5 * len(data.cameras))}
    assert seen == set(data.train_indices)


def test_resume_gives_exactly_the_same_result(data, tmp_path):
    straight = Trainer(data, SETTINGS, "cpu", use_gsplat=False)
    for _ in range(25):
        straight.train_step()
        if straight.step == 12:
            train.save_checkpoint(tmp_path / "c.pt", straight)
    torch.manual_seed(999)
    resumed = Trainer(data, SETTINGS, "cpu", use_gsplat=False)
    resumed.restore(torch.load(tmp_path / "c.pt", weights_only=True))
    while resumed.step < 25:
        resumed.train_step()
    for name, value in straight.parameters.items():
        assert torch.equal(value, resumed.parameters[name]), name


def test_resume_refuses_other_settings(data):
    trainer = Trainer(data, SETTINGS, "cpu", use_gsplat=False)
    state = copy.deepcopy(trainer.state())
    other = Trainer(data, replace(SETTINGS, steps=61), "cpu", use_gsplat=False)
    with pytest.raises(WorldScanError, match="other settings"):
        other.restore(state)


def test_full_run_from_files(data, tmp_path, monkeypatch):
    monkeypatch.setattr(train, "gsplat_available", lambda: False)
    monkeypatch.setattr(evaluate, "gsplat_available", lambda: False)
    scene = SceneFolder(tmp_path)
    dataset.save(scene.dataset, data)
    settings = replace(SETTINGS, steps=20, log_every=10, checkpoint_every=15)
    with pytest.raises(WorldScanError, match="Colab"):
        train.run(scene, settings)
    lines = []
    train.run(scene, settings, allow_cpu=True, log=lines.append)
    assert [line.split()[1] for line in lines] == ["10/20", "15/20", "20/20"]
    train.run(scene, settings, allow_cpu=True, log=lines.append)
    assert "Resumed at step 20" in lines[3]
    assert len(read_ply(scene.ply)) == 600
    result = evaluate.run(scene, with_lpips=False)
    assert result["test_images"] == 2 and 10 < result["psnr"] < 60
    assert set(scene.manifest()["steps"]) == {"train", "evaluate"}


def test_shrinking_keeps_the_field_of_view(data):
    small = shrink_dataset(data, 24)
    before, after = data.cameras[0], small.cameras[0]
    assert (after.width, after.height) == (24, 18) and small.images[0].shape == (18, 24, 3)
    assert after.fx / after.width == pytest.approx(before.fx / before.width)


def test_metrics_on_known_values():
    image = torch.rand(32, 32, 3, generator=torch.Generator().manual_seed(0))
    assert metrics.ssim(image, image).item() == pytest.approx(1)
    assert metrics.psnr(image * 0, image * 0 + 0.1) == pytest.approx(20)
    noisy = (image + 0.2 * torch.rand_like(image)).clamp(0, 1)
    assert metrics.ssim(image, noisy) < 0.99


def test_presets_are_ordered_by_cost():
    small, standard = PRESETS["small"], PRESETS["standard"]
    assert small.max_gaussians < standard.max_gaussians and small.max_side < standard.max_side
