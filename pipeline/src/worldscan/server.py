"""A small local server: the viewer, one scene, and text search in it.

It listens on this computer only. The text model runs on the CPU, so walking through a
scene and searching it need no NVIDIA GPU.
"""

from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from worldscan import compress
from worldscan.scene_folder import SceneFolder
from worldscan.search import Searcher

VIEWER = Path(__file__).parents[3] / "viewer" / "dist"


def create_app(scene: SceneFolder, searcher: Searcher | None, viewer: Path | None) -> FastAPI:
    app = FastAPI(title="WorldScan")
    # A compact scene has fewer Gaussians than the .ply file, in another order.
    order = compress.load_order(scene) if scene.compact.exists() else None
    # Refuses requests that other web sites send to this server under their own name.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.get("/api/scene")
    def describe() -> dict:
        file = scene.compact if scene.compact.exists() else scene.ply
        name = scene.root.resolve().name
        return {"name": name, "file": file.name, "search": searcher is not None}

    @app.get("/api/scene.ply")
    def ply() -> FileResponse:
        return FileResponse(scene.ply, media_type="application/octet-stream")

    @app.get("/api/scene.wsplat")
    def compact() -> FileResponse:
        if not scene.compact.exists():
            raise HTTPException(404, "This scene has no .wsplat file.")
        return FileResponse(scene.compact, media_type="application/octet-stream")

    @app.get("/api/cameras.json")
    def cameras() -> FileResponse:
        return FileResponse(scene.dataset / "cameras.json", media_type="application/json")

    @app.get("/api/search")
    def search(q: str = Query(min_length=1, max_length=200)) -> dict:
        if searcher is None:
            raise HTTPException(404, "This scene has no index. Run `worldscan index` first.")
        answer = searcher.search(q)
        chosen = torch.zeros(len(searcher.gaussians), dtype=torch.bool)
        for match in answer.matches:
            chosen[match.gaussians.cpu()] = True
        if order is not None:
            chosen = chosen[order]
        bits = np.packbits(chosen.numpy(), bitorder="little").tobytes()
        return {
            "query": q,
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

    if viewer is not None and viewer.exists():
        app.mount("/", StaticFiles(directory=viewer, html=True))
    return app
