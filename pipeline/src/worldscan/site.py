"""The web site: a gallery, uploads with their progress, and one address per room."""

import os
import shutil
import threading
import time
from collections import OrderedDict, defaultdict, deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from worldscan import bundle as bundles
from worldscan import index as indexes
from worldscan import library as rooms
from worldscan.dataset import read_cameras
from worldscan.demo import Demo
from worldscan.errors import WorldScanError
from worldscan.library import Library, Worker
from worldscan.ply import PlyError, read_ply
from worldscan.scene_folder import SceneFolder
from worldscan.search import Searcher
from worldscan.server import LOCAL_HOSTS, Engine, Room, add_room_routes

_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; img-src 'self' data: blob:; "
    "worker-src 'self' blob:; object-src 'none'; base-uri 'none'; form-action 'self'; "
    "frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",  # the address of a room is its key
}


@dataclass(frozen=True)
class SiteSettings:
    uploads: bool = False
    hosts: tuple[str, ...] = ()  # names of the site, besides localhost
    max_video_bytes: int = 1024**3
    max_scene_bytes: int = 768 * 1024**2  # two million Gaussians and their search index
    max_rooms: int = 50  # uploads kept at the same time
    max_queue: int = 5
    min_free_bytes: int = 5 * 1024**3
    uploads_per_hour: int = 5  # per visitor
    searches_per_minute: int = 30  # per visitor
    searchers: int = 2  # rooms kept in memory for searching


class Limiter:
    """At most `count` requests per visitor in `seconds`."""

    def __init__(self, count: int, seconds: float):
        self.count, self.seconds = count, seconds
        self._times: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def __call__(self, request: Request) -> None:
        now = time.monotonic()
        visitor = request.client.host if request.client else ""
        with self._lock:
            for name in [n for n, t in self._times.items() if t[-1] < now - self.seconds]:
                del self._times[name]
            times = self._times[visitor]
            while times and times[0] < now - self.seconds:
                times.popleft()
            if len(times) >= self.count:
                wait = int(times[0] + self.seconds - now) + 1
                raise HTTPException(429, "Too many requests. Wait a little and try again.",
                                    {"Retry-After": str(wait)})  # fmt: skip
            times.append(now)


class Engines:
    """The rooms searched last stay in memory; the text model is shared by all."""

    def __init__(self, library: Library, count: int, clip: Callable | None):
        self.library, self.count, self.make_clip, self.clip = library, count, clip, None
        self._kept: OrderedDict[str, Engine] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, room_id: str) -> Engine:
        with self._lock:
            if room_id not in self._kept:
                while len(self._kept) >= self.count:
                    self._kept.popitem(last=False)
                if self.clip is None:
                    from worldscan.regions import Clip

                    self.clip = self.make_clip() if self.make_clip else Clip("cpu")
                scene = self.library.scene(room_id)
                self._kept[room_id] = Engine.of(scene, Searcher(scene, clip=self.clip))
            self._kept.move_to_end(room_id)
            return self._kept[room_id]

    def forget(self, room_id: str) -> None:
        with self._lock:
            self._kept.pop(room_id, None)


async def _receive(request: Request, path: Path, limit: int) -> None:
    """Write the body to a file, counting: the announced length can be missing or wrong."""
    # Browsers only let other web sites send this type after asking, and the answer is no.
    if request.headers.get("content-type") != "application/octet-stream":
        raise HTTPException(415, "Send the file itself, as application/octet-stream.")
    too_large = HTTPException(413, f"The file is too large. The limit is {limit // 1024**2} MB.")
    announced = request.headers.get("content-length", "")
    if announced.isdigit() and int(announced) > limit:
        raise too_large
    size = 0
    temporary = path.with_name(path.name + ".tmp")
    try:
        with open(temporary, "wb") as file:
            async for chunk in request.stream():
                size += len(chunk)
                if size > limit:
                    raise too_large
                await run_in_threadpool(file.write, chunk)
        if not size:
            raise HTTPException(422, "The file is empty.")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _accept(received: Path, scene: SceneFolder, limit: int) -> None:
    """Put a checked result in the room: a result.zip, or a scene.ply that cannot be searched."""
    ply, index = received.with_name("received.ply"), received.with_name("received.npz")
    try:
        with open(received, "rb") as file:
            packed = file.read(4) == b"PK\x03\x04"
        if packed:
            bundles.unpack_result(received, ply, index, limit)
            received.unlink()
        else:
            os.replace(received, ply)
        count = len(read_ply(ply))
        if packed:
            indexes.load_untrusted(index, count, len(read_cameras(scene.dataset)))
            os.replace(index, scene.index)
        os.replace(ply, scene.ply)
    finally:
        for path in (received, ply, index):
            path.unlink(missing_ok=True)


def create_site(
    library: Library,
    viewer: Path,
    settings: SiteSettings | None = None,
    *,
    worker: Worker | None = None,
    demo: Demo | None = None,
    clip: Callable | None = None,
) -> FastAPI:
    settings = settings or SiteSettings()
    engines = Engines(library, settings.searchers, clip)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if worker:
            worker.start()
        if demo:
            demo.start(engines.get)
        yield
        if worker:
            await run_in_threadpool(worker.stop)

    app = FastAPI(title="WorldScan", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=[*LOCAL_HOSTS, *settings.hosts])

    @app.middleware("http")
    async def headers(request: Request, answer):
        response = await answer(request)
        response.headers.update(_HEADERS)
        if request.url.path.startswith(("/s/", "/api/rooms/")):
            response.headers["X-Robots-Tag"] = "noindex"
        return response

    def known(room_id: str) -> rooms.Room:
        room = library.get(room_id)
        if room is None or room.state == "deleting":
            raise HTTPException(404, "There is no room at this address.")
        return room

    Known = Annotated[rooms.Room, Depends(known)]

    def owned(room: Known, x_owner: Annotated[str, Header()] = "") -> rooms.Room:
        if not room.owned_by(x_owner):
            raise HTTPException(403, "Only the person who uploaded this room can do that.")
        return room

    Owned = Annotated[rooms.Room, Depends(owned)]

    def uploads_open() -> None:
        if not settings.uploads:
            raise HTTPException(403, "Uploads are turned off on this site.")

    def ready(room: Known) -> Room:
        if room.state != "ready":
            raise HTTPException(409, "This room is not ready yet.")
        scene = library.scene(room.id)
        engine = (lambda: engines.get(room.id)) if scene.index.exists() else None
        details = {"credit": room.credit, "credit_url": room.credit_url}
        return Room(scene, room.title, engine, details)

    @app.get("/api/site")
    def site() -> dict:
        found = [
            {"id": r.id, "title": r.title, "credit": r.credit, "credit_url": r.credit_url}
            for r in library.public()
        ]
        return {
            "uploads": settings.uploads,
            "max_video_bytes": settings.max_video_bytes,
            "demo": demo.state if demo else None,
            "rooms": found,
        }

    @app.post(
        "/api/rooms",
        status_code=201,
        dependencies=[
            Depends(uploads_open),
            Depends(Limiter(settings.uploads_per_hour, 3600)),
        ],
    )
    async def upload(
        request: Request, title: Annotated[str, Query(min_length=1, max_length=80)]
    ) -> dict:
        if library.count_uploads() >= settings.max_rooms:
            raise HTTPException(503, "This site is full. Try again later.")
        if len(library.pending()) >= settings.max_queue:
            raise HTTPException(503, "Too many videos are waiting. Try again later.")
        if shutil.disk_usage(library.root).free < settings.min_free_bytes:
            raise HTTPException(503, "The server has no space left. Try again later.")
        room_id = rooms.new_id()
        video = library.video(room_id)
        video.parent.mkdir()
        try:
            await _receive(request, video, settings.max_video_bytes)
            secret, owner = rooms.new_owner()
            library.add(room_id, title, "queued", owner=owner)
        except BaseException:  # also when the visitor closes the page
            shutil.rmtree(video.parent, ignore_errors=True)
            raise
        return {"id": room_id, "owner": secret}

    @app.get("/api/rooms/{room_id}")
    def status(room: Known) -> dict:
        ahead = 0
        if room.state == "queued":
            ahead = sum(r.created < room.created for r in library.pending())
        return {
            "id": room.id,
            "title": room.title,
            "state": room.state,
            "step": room.step,
            "error": room.error,
            "ahead": ahead,
        }

    @app.get("/api/rooms/{room_id}/preview.jpg")
    def preview(room: Known) -> FileResponse:
        path = library.preview(room.id)
        if not path.exists():
            raise HTTPException(404, "There is no picture yet.")
        return FileResponse(path, media_type="image/jpeg")

    @app.get("/api/rooms/{room_id}/bundle.zip")
    def bundle(room: Owned) -> FileResponse:
        if room.state != "waiting":
            raise HTTPException(409, "This room does not wait for training.")
        return FileResponse(library.scene(room.id).bundle, media_type="application/zip")

    @app.put("/api/rooms/{room_id}/result", dependencies=[Depends(uploads_open)])
    async def result(request: Request, room: Owned) -> dict:
        if room.state != "waiting":
            raise HTTPException(409, "This room does not wait for training.")
        scene = library.scene(room.id)
        received = scene.root / "received"
        await _receive(request, received, settings.max_scene_bytes)
        try:
            await run_in_threadpool(_accept, received, scene, settings.max_scene_bytes)
        except (PlyError, WorldScanError) as error:
            raise HTTPException(422, f"This is not a trained scene: {error}.") from None
        library.update(room.id, "queued", only_from="waiting")
        return {"state": "queued"}

    @app.delete("/api/rooms/{room_id}", status_code=204)
    def delete(room: Owned) -> None:
        engines.forget(room.id)
        # The worker removes a room it is busy with, once its program has stopped.
        if not library.update(room.id, "deleting", only_from="working"):
            library.remove(room.id)

    limit_search = Limiter(settings.searches_per_minute, 60)

    def visited(request: Request, room: Annotated[Room, Depends(ready)]) -> Room:
        if request.url.path.endswith("/api/search"):
            if demo and demo.preparing:  # else the visitor would wait minutes for an answer
                raise HTTPException(503, "Search is still being prepared.", {"Retry-After": "30"})
            limit_search(request)
        return room

    add_room_routes(app, "/s/{room_id}", visited)

    @app.get("/s/{room_id}", include_in_schema=False)
    def add_slash(room: Known) -> RedirectResponse:
        return RedirectResponse(f"/s/{room.id}/")

    @app.get("/s/{room_id}/", include_in_schema=False)
    def page(room_id: str) -> FileResponse:
        """The viewer when the room is ready, else the page that shows its progress."""
        room = library.get(room_id)
        name = "index.html" if room and room.state == "ready" else "site.html"
        found = room is not None and room.state != "deleting"
        return FileResponse(viewer / name, 200 if found else 404, {"Cache-Control": "no-store"})

    @app.get("/", include_in_schema=False)
    def home() -> FileResponse:
        return FileResponse(viewer / "site.html", headers={"Cache-Control": "no-cache"})

    app.mount("/", StaticFiles(directory=viewer))
    return app
