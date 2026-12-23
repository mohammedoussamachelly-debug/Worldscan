"""Command line. Every command is a thin layer over a function that notebooks also call."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Annotated

import typer

from worldscan import bundle as bundles
from worldscan import dataset, evaluate, frames, synthetic, train
from worldscan.errors import WorldScanError
from worldscan.render import render_reference
from worldscan.render.gsplat_backend import gsplat_available
from worldscan.scene_folder import SceneFolder

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)
Scene = Annotated[Path, typer.Argument(help="Scene folder.")]
Out = Annotated[Path, typer.Option("--out", help="Scene folder to create.")]
Preset = Annotated[str, typer.Option(help=f"One of: {', '.join(train.PRESETS)}.")]


def _show(title: str, result: dict) -> None:
    print(f"{title}: {json.dumps({k: v for k, v in result.items() if k != 'settings'})}")


def _settings(preset: str, steps: int | None) -> train.TrainSettings:
    if preset not in train.PRESETS:
        raise WorldScanError(f"Unknown preset {preset}. Choose: {', '.join(train.PRESETS)}.")
    settings = train.PRESETS[preset]
    return settings if steps is None else replace(settings, steps=steps)


@app.command("frames")
def frames_command(video: Path, out: Out, max_frames: int = 240) -> None:
    """Choose sharp, evenly spread frames from a video."""
    settings = frames.FrameSettings(max_frames=max_frames)
    _show("frames", frames.run(video, SceneFolder(out), settings))


@app.command("poses")
def poses_command(
    scene: Scene,
    images: Annotated[Path | None, typer.Option(help="Use this folder of photos.")] = None,
    exhaustive: Annotated[
        bool, typer.Option(help="Match all pairs from the start (unordered photos).")
    ] = False,
) -> None:
    """Estimate the camera of each frame with COLMAP."""
    from worldscan import poses

    settings = poses.PoseSettings(exhaustive=exhaustive)
    _show("poses", poses.run(SceneFolder(scene), images, settings))


@app.command("train")
def train_command(
    scene: Scene,
    preset: Preset = "standard",
    steps: int | None = None,
    restart: Annotated[bool, typer.Option(help="Ignore the saved checkpoint.")] = False,
    cpu: Annotated[bool, typer.Option(help="Slow reference renderer: tiny scenes only.")] = False,
) -> None:
    """Train the Gaussians. Resumes by itself after an interruption."""
    settings = _settings(preset, steps)
    _show("train", train.run(SceneFolder(scene), settings, restart=restart, allow_cpu=cpu))


@app.command("evaluate")
def evaluate_command(scene: Scene, lpips: bool = True) -> None:
    """Compare renders with the images held out of training."""
    _show("evaluate", evaluate.run(SceneFolder(scene), with_lpips=lpips))


@app.command("bundle")
def bundle_command(scene: Scene) -> None:
    """Pack the scene into bundle.zip, for Colab."""
    print(bundles.pack(SceneFolder(scene)))


@app.command("unbundle")
def unbundle_command(bundle: Path, out: Out) -> None:
    """Unpack a bundle into a scene folder."""
    bundles.unpack(bundle, SceneFolder(out))


@app.command("synthetic")
def synthetic_command(out: Out) -> None:
    """Create the small synthetic room, which trains without a GPU."""
    import torch

    made = synthetic.make_scene()
    with torch.no_grad():
        renders = [render_reference(made.gaussians, c).rgb.clamp(0, 1) for c in made.cameras]
    images = [(r * 255).round().byte() for r in renders]
    colours = torch.full_like(made.gaussians.means, 0.5)
    scene = SceneFolder(out)
    data = dataset.Dataset(made.cameras, images, made.gaussians.means, colours)
    dataset.save(scene.dataset, data)
    scene.record("synthetic", images=len(images))
    print(scene.dataset)


@app.command()
def reconstruct(video: Path, out: Out, preset: Preset = "standard") -> None:
    """Video to 3D scene. Without an NVIDIA GPU, stops before training and packs a bundle."""
    settings = _settings(preset, None)
    frames_command(video, out)
    poses_command(out)
    if not gsplat_available():
        print(f"\nNo GPU with gsplat here. Bundle ready: {bundles.pack(SceneFolder(out))}")
        print("Next: open notebooks/01_train_colab.ipynb on Colab and give it this file.")
        return
    _show("train", train.run(SceneFolder(out), settings))
    evaluate_command(out)


def main() -> None:
    try:
        app()
    except WorldScanError as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
