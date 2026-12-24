"""The rooms of the web site: a table of jobs, a folder per room, and the worker.

There are few jobs and each takes minutes, so a SQLite table is the whole queue. Each step
runs as a `worldscan` command in its own process: a damaged video can crash or freeze that
process, but not the web site, and it can be stopped after a time limit.
"""

from __future__ import annotations

import hashlib
import logging
import os
import secrets
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import cv2
import torch

from worldscan.dataset import read_cameras
from worldscan.errors import WorldScanError
from worldscan.render.gsplat_backend import gsplat_available
from worldscan.scene_folder import SceneFolder

log = logging.getLogger("worldscan")

# queued -> working -> waiting (for a GPU) -> queued -> working -> ready, or failed.
_TABLE = """
create table if not exists rooms (
    id text primary key,
    title text not null,
    owner text,             -- hash of the owner's secret; null when added with `publish`
    public integer not null default 0,
    credit text,
    credit_url text,
    state text not null,
    step text,              -- what the worker is doing
    error text,
    created real not null
)
"""
_PUBLISHED = ("scene.ply", "scene.wsplat", "wsplat-order.npy", "index.npz")


@dataclass(frozen=True)
class Room:
    id: str
    title: str
    owner: str | None
    public: bool
    credit: str | None
    credit_url: str | None
    state: str
    step: str | None
    error: str | None
    created: float

    def owned_by(self, secret: str) -> bool:
        return self.owner is not None and secrets.compare_digest(self.owner, _hash(secret))


def _hash(secret: str) -> str:
    return hashlib.sha256(secret.encode()).hexdigest()


class Library:
    def __init__(self, root: Path):
        self.root = root.resolve()
        (self.root / "rooms").mkdir(parents=True, exist_ok=True)
        with self._database() as database:
            database.execute(_TABLE)

    @contextmanager
    def _database(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.root / "rooms.db", timeout=30)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _select(self, rest: str, *values) -> list[Room]:
        with self._database() as database:
            rows = database.execute(f"select * from rooms {rest}", values).fetchall()
        return [Room(**{**dict(row), "public": bool(row["public"])}) for row in rows]

    def get(self, room_id: str) -> Room | None:
        return next(iter(self._select("where id = ?", room_id)), None)

    def public(self) -> list[Room]:
        return self._select("where public = 1 and state = 'ready' order by created desc")

    def pending(self) -> list[Room]:
        return self._select("where state in ('queued', 'working') order by created")

    def count_uploads(self) -> int:
        return len(self._select("where owner is not null and state != 'failed'"))

    def scene(self, room_id: str) -> SceneFolder:
        """Only for the id of a room in the table, never for text sent by a browser."""
        return SceneFolder(self.root / "rooms" / room_id)

    def video(self, room_id: str) -> Path:
        return self.scene(room_id).root / "upload.video"

    def preview(self, room_id: str) -> Path:
        return self.scene(room_id).root / "preview.jpg"

    def add(self, room_id: str, title: str, state: str, **details) -> Room:
        values = {"id": room_id, "title": title, "state": state, "created": time.time(), **details}
        names, marks = ", ".join(values), ", ".join("?" * len(values))
        with self._database() as database:
            database.execute(f"insert into rooms ({names}) values ({marks})", [*values.values()])
        return self.get(room_id)

    def update(self, room_id: str, state: str, *, step=None, error=None, only_from=None) -> bool:
        """Change the state. With `only_from`, only when it has that state now."""
        with self._database() as database:
            changed = database.execute(
                "update rooms set state = ?, step = ?, error = ? "
                "where id = ? and state = coalesce(?, state)",
                (state, step, error, room_id, only_from),
            )
        return changed.rowcount == 1

    def remove(self, room_id: str) -> None:
        """Files first: if that fails, the room is still listed and can be deleted again."""
        folder = self.scene(room_id).root
        if folder.exists():
            shutil.rmtree(folder)
        with self._database() as database:
            database.execute("delete from rooms where id = ?", (room_id,))


def new_id() -> str:
    """128 random bits: whoever has the link can see the room, nobody can guess it."""
    return secrets.token_urlsafe(16)


def new_owner() -> tuple[str, str]:
    """A secret for the person who uploads, and its hash for the table."""
    secret = secrets.token_urlsafe(32)
    return secret, _hash(secret)


def make_preview(scene: SceneFolder, out: Path, width: int = 640) -> None:
    images = [scene.dataset / "images" / c.name for c in read_cameras(scene.dataset)]
    image = cv2.imread(str(images[len(images) // 2]), cv2.IMREAD_COLOR)
    if image is None:
        raise WorldScanError(f"{images[len(images) // 2]} is not a readable image.")
    size = (width, round(image.shape[0] * width / image.shape[1]))
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    out.write_bytes(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes())


def publish(
    library: Library, scene: SceneFolder, title: str, credit: str | None, credit_url: str | None
) -> Room:
    """Copy a finished scene to the public gallery. The training photos are not copied."""
    if credit_url and not credit_url.startswith(("https://", "http://")):
        raise WorldScanError("The credit address must start with https:// or http://.")
    scene.require(scene.ply, "train")
    room_id = new_id()
    copy = library.scene(room_id)
    copy.dataset.mkdir(parents=True)
    try:
        for name in _PUBLISHED:
            if (scene.root / name).exists():
                shutil.copy2(scene.root / name, copy.root / name)  # keeps the dates
        shutil.copy2(scene.dataset / "cameras.json", copy.dataset / "cameras.json")
        make_preview(scene, library.preview(room_id))
        details = {"public": 1, "credit": credit, "credit_url": credit_url}
        return library.add(room_id, title, "ready", **details)
    except BaseException:
        shutil.rmtree(copy.root, ignore_errors=True)
        raise


class Cancelled(Exception):
    """The owner deleted the room while it was being processed."""


def _stop(process: subprocess.Popen) -> None:
    """Stop a step together with the programs it started, such as ffmpeg."""
    if os.name == "nt":
        command = ["taskkill", "/T", "/F", "/PID", str(process.pid)]
        subprocess.run(command, capture_output=True)
    else:
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()


class Worker:
    """Does the jobs one by one, oldest first."""

    def __init__(self, library: Library, *, time_limit: float = 3 * 3600, poll: float = 1.0):
        self.library, self.time_limit, self.poll = library, time_limit, poll
        self._stopping = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="worker", daemon=True)

    def start(self) -> None:
        for path in (self.library.root / "rooms").glob("*/upload.video.tmp"):
            shutil.rmtree(path.parent)  # the server stopped during an upload
        for room in self.library._select("where state = 'working'"):
            self.library.update(room.id, "queued")  # the server stopped in the middle
        for room in self.library._select("where state = 'deleting'"):
            self.library.remove(room.id)
        self._thread.start()

    def stop(self) -> None:
        self._stopping.set()
        self._thread.join()

    def _loop(self) -> None:
        while not self._stopping.is_set():
            waiting = [r for r in self.library.pending() if r.state == "queued"]
            if waiting:
                self.work(waiting[0].id)
            else:
                self._stopping.wait(self.poll)

    def work(self, room_id: str) -> None:
        library = self.library
        if not library.update(room_id, "working", only_from="queued"):
            return
        try:
            state = self._process(room_id)
            if not library.update(room_id, state, only_from="working"):
                raise Cancelled
        except Cancelled:
            if not self._stopping.is_set():
                library.remove(room_id)
        except Exception as error:
            if not isinstance(error, WorldScanError):
                log.exception("a job failed")
            known = isinstance(error, WorldScanError)
            text = str(error) if known else "Something went wrong on the server."
            # Nothing of a failed upload is kept: it shows the inside of a home.
            shutil.rmtree(library.scene(room_id).root, ignore_errors=True)
            if not library.update(room_id, "failed", error=text, only_from="working"):
                library.remove(room_id)

    def _process(self, room_id: str) -> str:
        library, scene = self.library, self.library.scene(room_id)
        root, video = str(scene.root), library.video(room_id)
        if not scene.ply.exists():
            if not scene.bundle.exists():
                if video.exists():
                    self._step(room_id, "frames", "frames", str(video), "--out", root)
                    video.unlink()  # with its sound, date and place
                self._step(room_id, "cameras", "poses", root)
                make_preview(scene, library.preview(room_id))
                self._step(room_id, "packing", "bundle", root)
                shutil.rmtree(scene.frames)
                shutil.rmtree(scene.colmap)
            if not gsplat_available():
                return "waiting"
            self._step(room_id, "training", "train", root)
        if torch.cuda.is_available():
            for step, command in (("search", "index"), ("compression", "compress")):
                if command == "index" and scene.index.exists():
                    continue  # it came with the trained scene
                try:
                    self._step(room_id, step, command, root)
                except WorldScanError:  # logged; the room can be visited without it
                    continue
        return "ready"

    def _step(self, room_id: str, step: str, *command: str) -> None:
        if not self.library.update(room_id, "working", step=step, only_from="working"):
            raise Cancelled
        output = self.library.scene(room_id).root / "step.log"
        deadline = time.monotonic() + self.time_limit
        with open(output, "wb") as file:
            process = subprocess.Popen(
                [sys.executable, "-m", "worldscan.cli", *command],
                stdin=subprocess.DEVNULL, stdout=file, stderr=subprocess.STDOUT,
                start_new_session=os.name != "nt",
            )  # fmt: skip
            while process.poll() is None:
                room = self.library.get(room_id)
                if self._stopping.is_set() or room is None or room.state != "working":
                    _stop(process)
                    raise Cancelled
                if time.monotonic() > deadline:
                    _stop(process)
                    raise WorldScanError("This took too long and was stopped. Try a shorter video.")
                time.sleep(min(self.poll, 0.5))
        if process.returncode:
            text = output.read_text(encoding="utf-8", errors="replace")
            log.warning("step %s failed:\n%s", step, text[-2000:])
            _, found, message = text.rpartition("Error: ")
            if process.returncode == 1 and found and "Traceback" not in text:
                # Written for the person who films. The path of the server is not for them.
                raise WorldScanError(message.strip().replace(str(self.library.root), ""))
            raise WorldScanError(f"The step “{step}” stopped unexpectedly.")
        output.unlink()
