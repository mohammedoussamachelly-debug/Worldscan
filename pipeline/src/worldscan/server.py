"""What the browser needs of a scene: its files, and text search in it.

`worldscan view` serves one scene, on this computer only. `worldscan serve` (site.py) uses
the same routes for many. The text model runs on the CPU, so walking through a scene and
searching it need no NVIDIA GPU.
"""

import base64
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated

import numpy as np
import torch
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from torch import Tensor

from worldscan import compress
from worldscan.scene_folder import SceneFolder
from worldscan.search import Searcher

VIEWER = Path(__file__).parents[3] / "viewer" / "dist"
LOCAL_HOSTS = ["127.0.0.1", "localhost"]


@dataclass(frozen=True)
class Engine:
    """A scene in memory, ready to be searched."""

    searcher: Searcher
    # A compact scene has fewer Gaussians than the .ply file, in another order.
    order: Tensor | None

    @staticmethod
    def of(scene: SceneFolder, searcher: Searcher) -> "Engine":
        return Engine(searcher, compress.load_order(scene) if scene.compact.exists() else None)

    def answer(self, text: str) -> dict:
        answer = self.searcher.search(text)
        chosen = torch.zeros(len(self.searcher.gaussians), dtype=torch.bool)
        for match in answer.matches:
            chosen[match.gaussians.cpu()] = True
        if self.order is not None:
            chosen = chosen[self.order]
        bits = np.packbits(chosen.numpy(), bitorder="little").tobytes()
        return {
            "query": text,
            "confidence": round(answer.confidence, 3),
            "matches": [
                {
                    "score": round(match.score, 3),
                    "centre": match.centre.tolist(),
                    "camera": camera,
                    "gaussians": len(match.gaussians),
                }
                for match, camera in zip(answer.matches, answer.cameras, strict=True)
            ],
            # One bit per Gaussian, in the order of the file that /api/scene names.
            "highlight": base64.b64encode(bits).decode("ascii") if answer.matches else "",
        }


@dataclass(frozen=True)
class Room:
    scene: SceneFolder
    name: str
    engine: Callable[[], Engine] | None  # None when the scene has no index
    details: dict = field(default_factory=dict)  # shown by the viewer, such as the credit


def add_room_routes(app: FastAPI, prefix: str, find: Callable[..., Room]) -> None:
    """Add the addresses that the viewer asks for. `find` gives the room of a request."""
    Found = Annotated[Room, Depends(find)]

    @app.get(f"{prefix}/api/scene")
    def describe(room: Found) -> dict:
        file = room.scene.compact if room.scene.compact.exists() else room.scene.ply
        search = room.engine is not None
        return {"name": room.name, "file": file.name, "search": search, **room.details}

    @app.get(f"{prefix}/api/scene.ply")
    def ply(room: Found) -> FileResponse:
        return FileResponse(room.scene.ply, media_type="application/octet-stream")

    @app.get(f"{prefix}/api/scene.wsplat")
    def compact(room: Found) -> FileResponse:
        if not room.scene.compact.exists():
            raise HTTPException(404, "This scene has no .wsplat file.")
        return FileResponse(room.scene.compact, media_type="application/octet-stream")

    @app.get(f"{prefix}/api/cameras.json")
    def cameras(room: Found) -> FileResponse:
        return FileResponse(room.scene.dataset / "cameras.json", media_type="application/json")

    @app.get(f"{prefix}/api/search")
    def search(room: Found, q: Annotated[str, Query(min_length=1, max_length=200)]) -> dict:
        if room.engine is None:
            raise HTTPException(404, "This scene has no index. Run `worldscan index` first.")
        return room.engine().answer(q)


def create_app(scene: SceneFolder, searcher: Searcher | None, viewer: Path | None) -> FastAPI:
    app = FastAPI(title="WorldScan")
    # Refuses requests that other web sites send to this server under their own name.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=LOCAL_HOSTS)
    engine = Engine.of(scene, searcher) if searcher else None
    room = Room(scene, scene.root.resolve().name, (lambda: engine) if engine else None)
    add_room_routes(app, "", lambda: room)
    if viewer is not None and viewer.exists():
        app.mount("/", StaticFiles(directory=viewer, html=True))
    return app
