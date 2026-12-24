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


@app.command("compress")
def compress_command(
    scene: Scene,
    keep_weight: Annotated[
        float, typer.Option(min=0.5, max=1, help="Lower is smaller and less exact.")
    ] = 0.999,
) -> None:
    """Write scene.wsplat, a small copy of the scene for the web."""
    from worldscan import compress

    settings = compress.CompressSettings(keep_weight=keep_weight)
    _show("compress", compress.run(SceneFolder(scene), settings))


@app.command("index")
def index_command(
    scene: Scene,
    method: Annotated[str, typer.Option(help="regions (SAM 2) or patches (baseline).")] = "regions",
    max_images: int = 100,
) -> None:
    """Make a trained scene searchable with text."""
    from worldscan import index

    settings = index.IndexSettings(method=method, max_images=max_images)
    _show("index", index.run(SceneFolder(scene), settings))


@app.command("search")
def search_command(scene: Scene, text: str) -> None:
    """Find an object in an indexed scene."""
    from worldscan.search import Searcher

    searcher = Searcher(SceneFolder(scene))
    answer = searcher.search(text)
    if not answer.matches:
        print(f"Not found: {text} (confidence {answer.confidence:.2f})")
    for match, camera in zip(answer.matches, answer.cameras, strict=True):
        place = ", ".join(f"{v:.2f}" for v in match.centre.tolist())
        name = searcher.cameras[camera].name
        print(f"score {match.score:.2f}  at ({place})  best seen in {name}")


@app.command("view")
def view_command(scene: Scene, port: int = 8000) -> None:
    """Walk through a scene in the browser, and search it if it has an index."""
    import uvicorn

    from worldscan import server
    from worldscan.search import Searcher

    folder = SceneFolder(scene)
    folder.require(folder.ply, "train")
    if not server.VIEWER.exists():
        raise WorldScanError("The viewer is not built. In viewer/: npm install, npm run build.")
    searcher = Searcher(folder) if folder.index.exists() else None
    print(f"Open http://127.0.0.1:{port}")
    app_ = server.create_app(folder, searcher, server.VIEWER)
    uvicorn.run(app_, host="127.0.0.1", port=port, log_level="warning")


Data = Annotated[Path, typer.Option("--data", help="Folder that holds the rooms of the site.")]


@app.command("publish")
def publish_command(
    scene: Scene,
    title: Annotated[str, typer.Option(help="Name shown in the gallery.")],
    data: Data = Path("runs/site"),
    credit: Annotated[str | None, typer.Option(help="Author and licence of the photos.")] = None,
    credit_url: Annotated[str | None, typer.Option(help="Where the photos come from.")] = None,
) -> None:
    """Copy a scene to the gallery of the web site. Everyone who can open the site sees it."""
    from worldscan import library

    room = library.publish(library.Library(data), SceneFolder(scene), title, credit, credit_url)
    print(f"In the gallery, at /s/{room.id}/")


@app.command("serve")
def serve_command(
    data: Data = Path("runs/site"),
    uploads: Annotated[bool, typer.Option(help="Let visitors upload videos.")] = False,
    demo: Annotated[
        bool, typer.Option(help="Download an example room (390 MB) and prepare search.")
    ] = False,
    host: Annotated[str, typer.Option(help="Address to listen on.")] = "127.0.0.1",
    port: int = 8000,
    allow_host: Annotated[
        list[str] | None, typer.Option(help="Name of the site, such as rooms.example.org.")
    ] = None,
) -> None:
    """Run the web site: gallery, uploads and private links."""
    import uvicorn

    from worldscan import library, server, site
    from worldscan.demo import Demo

    if not (server.VIEWER / "site.html").exists():
        raise WorldScanError("The viewer is not built. In viewer/: npm install, npm run build.")
    rooms = library.Library(data)
    settings = site.SiteSettings(uploads=uploads, hosts=tuple(allow_host or ()))
    worker = library.Worker(rooms) if uploads else None
    example = Demo(rooms) if demo else None
    print(f"Open http://localhost:{port}", flush=True)
    app_ = site.create_site(rooms, server.VIEWER, settings, worker=worker, demo=example)
    uvicorn.run(app_, host=host, port=port, log_level="warning")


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
