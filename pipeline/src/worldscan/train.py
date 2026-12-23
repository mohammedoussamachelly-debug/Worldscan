"""Fit Gaussians to the training images.

With gsplat, the number of Gaussians grows with the MCMC strategy (Kheradmand et al.
2024) up to a fixed cap, which also bounds the memory. Without a GPU, the reference
renderer trains a fixed number of Gaussians: enough for tests and development.
"""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from scipy.spatial import cKDTree
from torch import Tensor

from worldscan import dataset as datasets
from worldscan import sh
from worldscan.cameras import Camera
from worldscan.dataset import Dataset
from worldscan.errors import WorldScanError
from worldscan.gaussians import Gaussians
from worldscan.metrics import psnr, ssim
from worldscan.ply import write_ply
from worldscan.render import Renderer, render_reference
from worldscan.render.gsplat_backend import gsplat_available, render_gsplat
from worldscan.scene_folder import SceneFolder

CHECKPOINT_VERSION = 1


@dataclass(frozen=True)
class TrainSettings:
    steps: int = 30_000
    max_gaussians: int = 1_000_000
    max_side: int = 1600  # images larger than this are reduced
    sh_degree: int = 3
    sh_every: int = 1000  # steps between two increases of the colour detail
    ssim_weight: float = 0.2
    opacity_penalty: float = 0.01  # these two let useless Gaussians fade and be reused
    scale_penalty: float = 0.01
    initial_opacity: float = 0.5
    initial_scale: float = 0.1
    lr_means: float = 1.6e-4  # multiplied by the scene size; falls to 1% at the end
    lr_scales: float = 5e-3
    lr_opacities: float = 5e-2
    lr_quats: float = 1e-3
    lr_sh0: float = 2.5e-3
    lr_sh_rest: float = 2.5e-3 / 20
    log_every: int = 500
    checkpoint_every: int = 5000  # one checkpoint is about 0.7 GB per million Gaussians
    seed: int = 0


# "small" aims at a 6 GB GPU. Whether it fits is decided by a measurement, not here.
PRESETS = {
    "small": TrainSettings(
        steps=15_000, max_gaussians=300_000, max_side=960, sh_degree=2, checkpoint_every=2500
    ),
    "standard": TrainSettings(),
}


def shrink(camera: Camera, image: Tensor, max_side: int) -> tuple[Camera, Tensor]:
    import cv2

    side = max(camera.width, camera.height)
    if side <= max_side:
        return camera, image
    width, height = (round(s * max_side / side) for s in (camera.width, camera.height))
    small = cv2.resize(image.numpy(), (width, height), interpolation=cv2.INTER_AREA)
    sx, sy = width / camera.width, height / camera.height
    resized = Camera(
        camera.world_to_camera, camera.fx * sx, camera.fy * sy, camera.cx * sx, camera.cy * sy,
        width, height, camera.name,
    )  # fmt: skip
    return resized, torch.from_numpy(small)


def shrink_dataset(data: Dataset, max_side: int) -> Dataset:
    pairs = [shrink(c, i, max_side) for c, i in zip(data.cameras, data.images, strict=True)]
    return Dataset([c for c, _ in pairs], [i for _, i in pairs], data.points, data.colours)


def initial_parameters(data: Dataset, settings: TrainSettings) -> dict[str, Tensor]:
    """One Gaussian per COLMAP point, as wide as the distance to its neighbours."""
    points, colours = data.points, data.colours
    if len(points) < 4:
        raise WorldScanError(f"Only {len(points)} 3D points: the cameras were not found well.")
    if len(points) > settings.max_gaussians:
        rng = torch.Generator().manual_seed(settings.seed)
        keep = torch.randperm(len(points), generator=rng)[: settings.max_gaussians]
        points, colours = points[keep], colours[keep]
    distances, _ = cKDTree(points.numpy()).query(points.numpy(), k=4)
    spacing = torch.from_numpy((distances[:, 1:] ** 2).mean(1) ** 0.5).float().clamp_min(1e-6)
    n = len(points)
    opacity = torch.tensor(settings.initial_opacity)
    return {
        "means": points.clone(),
        "scales": (spacing * settings.initial_scale).log()[:, None].repeat(1, 3),
        "quats": torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1),
        "opacities": torch.full((n,), torch.logit(opacity).item()),
        "sh0": sh.from_rgb(colours)[:, None],
        "shN": torch.zeros(n, (settings.sh_degree + 1) ** 2 - 1, 3),
    }


class Trainer:
    def __init__(self, data: Dataset, settings: TrainSettings, device: str, use_gsplat: bool):
        self.settings, self.device, self.use_gsplat = settings, device, use_gsplat
        self.data = shrink_dataset(data, settings.max_side)
        self.extent = self.data.extent
        self.step, self.seconds = 0, 0.0
        self.order: list[int] = []
        self.render: Renderer = render_gsplat if use_gsplat else render_reference
        torch.manual_seed(settings.seed)
        self._set_parameters(initial_parameters(self.data, settings))
        self.strategy = None
        if use_gsplat:
            from gsplat import MCMCStrategy

            # Stop adding Gaussians at 5/6 of the training, as in the paper (25k of 30k).
            self.strategy = MCMCStrategy(
                cap_max=settings.max_gaussians, refine_stop_iter=settings.steps * 5 // 6
            )
            self.strategy.check_sanity(self.parameters, self.optimizers)
            self.strategy_state = self.strategy.initialize_state()

    def _set_parameters(self, values: dict[str, Tensor]) -> None:
        s = self.settings
        rates = {
            "means": s.lr_means * self.extent, "scales": s.lr_scales, "quats": s.lr_quats,
            "opacities": s.lr_opacities, "sh0": s.lr_sh0, "shN": s.lr_sh_rest,
        }  # fmt: skip
        self.parameters = torch.nn.ParameterDict(
            {k: torch.nn.Parameter(v.to(self.device)) for k, v in values.items()}
        )
        self.optimizers = {
            name: torch.optim.Adam([self.parameters[name]], lr=rate, eps=1e-15)
            for name, rate in rates.items()
        }

    def gaussians(self, sh_degree: int | None = None) -> Gaussians:
        p = self.parameters
        degree = self.settings.sh_degree if sh_degree is None else sh_degree
        return Gaussians(
            means=p["means"],
            quats=p["quats"],
            log_scales=p["scales"],
            logit_opacities=p["opacities"],
            sh=torch.cat([p["sh0"], p["shN"][:, : (degree + 1) ** 2 - 1]], dim=1),
        )

    def _next_view(self) -> int:
        """Go through all training images in random order, then shuffle again."""
        if not self.order:
            train = self.data.train_indices
            self.order = [train[i] for i in torch.randperm(len(train)).tolist()]
        return self.order.pop()

    def train_step(self) -> float:
        s = self.settings
        rate = s.lr_means * self.extent * 0.01 ** (self.step / s.steps)
        self.optimizers["means"].param_groups[0]["lr"] = rate

        index = self._next_view()
        camera = self.data.cameras[index].to(self.device)
        target = self.data.images[index].to(self.device).float() / 255
        degree = min(self.step // s.sh_every, s.sh_degree)
        image = self.render(self.gaussians(degree), camera).rgb
        loss = (1 - s.ssim_weight) * (image - target).abs().mean()
        loss = loss + s.ssim_weight * (1 - ssim(image, target))
        if self.strategy is not None:
            loss = loss + s.opacity_penalty * self.parameters["opacities"].sigmoid().mean()
            loss = loss + s.scale_penalty * self.parameters["scales"].exp().mean()
        loss.backward()
        for optimizer in self.optimizers.values():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if self.strategy is not None:
            self.strategy.step_post_backward(
                self.parameters, self.optimizers, self.strategy_state, self.step, {}, lr=rate
            )
        self.step += 1
        return loss.item()

    def state(self) -> dict:
        """Everything that is needed to continue exactly where training stopped."""
        return {
            "version": CHECKPOINT_VERSION,
            "settings": asdict(self.settings),
            "step": self.step,
            "seconds": self.seconds,
            "order": self.order,
            "parameters": {k: v.detach() for k, v in self.parameters.items()},
            "optimizers": {k: v.state_dict() for k, v in self.optimizers.items()},
            "rng": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state() if self.device == "cuda" else None,
        }

    def restore(self, state: dict) -> None:
        if state["version"] != CHECKPOINT_VERSION or state["settings"] != asdict(self.settings):
            raise WorldScanError(
                "The checkpoint was made with other settings. Use the same settings to "
                "resume, or pass --restart to train from the beginning."
            )
        self._set_parameters(state["parameters"])
        for name, optimizer in self.optimizers.items():
            optimizer.load_state_dict(state["optimizers"][name])
        self.step, self.seconds, self.order = state["step"], state["seconds"], state["order"]
        torch.set_rng_state(state["rng"].cpu())
        if self.device == "cuda" and state["rng_cuda"] is not None:
            torch.cuda.set_rng_state(state["rng_cuda"].cpu())


def save_checkpoint(path: Path, trainer: Trainer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(trainer.state(), temporary)
    os.replace(temporary, path)


def hardware(device: str) -> dict:
    if device != "cuda":
        return {"device": "cpu"}
    memory = torch.cuda.get_device_properties(0).total_memory
    return {"device": torch.cuda.get_device_name(0), "memory_gb": round(memory / 1024**3, 1)}


def run(
    scene: SceneFolder, settings: TrainSettings, *, restart: bool = False,
    allow_cpu: bool = False, log=print,
) -> dict:  # fmt: skip
    use_gsplat = gsplat_available()
    if not use_gsplat and not allow_cpu:
        raise WorldScanError(
            "Training needs an NVIDIA GPU with gsplat, and none was found here. Run "
            "`worldscan bundle`, then notebooks/01_train_colab.ipynb on Colab."
        )
    device = "cuda" if use_gsplat else "cpu"
    trainer = Trainer(datasets.load(scene.dataset), settings, device, use_gsplat)
    checkpoint = scene.checkpoints / "latest.pt"
    if checkpoint.exists() and not restart:
        trainer.restore(torch.load(checkpoint, map_location=device, weights_only=True))
        log(f"Resumed at step {trainer.step}.")
    if use_gsplat:
        torch.cuda.reset_peak_memory_stats()

    while trainer.step < settings.steps:
        start, first, total = time.perf_counter(), trainer.step, 0.0
        while True:
            total += trainer.train_step()
            save = trainer.step % settings.checkpoint_every == 0 or trainer.step == settings.steps
            if save or trainer.step % settings.log_every == 0:
                break
        if use_gsplat:
            torch.cuda.synchronize()
        trainer.seconds += time.perf_counter() - start  # excludes writing the checkpoint
        log(
            f"step {trainer.step}/{settings.steps}  loss {total / (trainer.step - first):.4f}  "
            f"{len(trainer.parameters['means']):,} Gaussians  {trainer.seconds / 60:.1f} min"
        )
        if save:
            save_checkpoint(checkpoint, trainer)

    gaussians = trainer.gaussians()
    write_ply(scene.ply, gaussians)
    result = {
        "settings": asdict(settings),
        "renderer": "gsplat" if use_gsplat else "reference",
        "hardware": hardware(device),
        "gaussians": len(gaussians),
        "training_seconds": round(trainer.seconds, 1),
        "train_images": len(trainer.data.train_indices),
    }
    if use_gsplat:
        result["peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    scene.record("train", **result)
    return result


@torch.no_grad()
def quick_psnr(trainer: Trainer, index: int) -> float:
    camera = trainer.data.cameras[index].to(trainer.device)
    target = trainer.data.images[index].to(trainer.device).float() / 255
    return psnr(trainer.render(trainer.gaussians(), camera).rgb.clamp(0, 1), target)
