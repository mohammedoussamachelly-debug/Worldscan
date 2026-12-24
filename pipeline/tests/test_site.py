"""The web site: who can do what, what is refused, and what is deleted."""

import base64
import io
import shutil
import sys
import time
import zipfile
from dataclasses import replace

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient
from test_frames import make_video, needs_ffmpeg
from test_server import FakeClip
from test_server import scene as scene  # the fixture

import textured_room
from worldscan import bundle, compress, demo, frames, library
from worldscan.errors import WorldScanError
from worldscan.index import load, save
from worldscan.library import Library, Worker
from worldscan.scene_folder import SceneFolder
from worldscan.site import SiteSettings, create_site
from worldscan.synthetic import OBJECTS, make_scene

BINARY = {"content-type": "application/octet-stream"}


@pytest.fixture
def rooms(tmp_path) -> Library:
    return Library(tmp_path / "site")


def visit(rooms: Library, tmp_path, demo=None, **settings) -> TestClient:
    viewer = tmp_path / "dist"
    viewer.mkdir(exist_ok=True)
    for name in ("index", "site"):
        (viewer / f"{name}.html").write_text(name)
    options = SiteSettings(**{"uploads": True, "min_free_bytes": 0, **settings})
    app = create_site(rooms, viewer, options, clip=FakeClip, demo=demo)
    return TestClient(app, base_url="http://localhost")


def upload(client: TestClient, body=b"video", title="Room") -> dict:
    reply = client.post("/api/rooms", params={"title": title}, content=body, headers=BINARY)
    assert reply.status_code == 201, reply.text
    return reply.json()


@pytest.fixture
def published(rooms, scene, tmp_path):
    source = SceneFolder(tmp_path / "made")
    (source.dataset / "images").mkdir(parents=True)
    for name in ("scene.ply", "index.npz", "dataset/cameras.json"):
        (source.root / name).write_bytes((scene.root / name).read_bytes())
    image = np.full((60, 80, 3), 90, np.uint8)
    for camera in compress.read_cameras(source.dataset):
        cv2.imwrite(str(source.dataset / "images" / camera.name), image)
    compress.run(source)
    return library.publish(rooms, source, "Test <b>room</b>", "Someone, CC BY", "https://a.example")


def test_a_published_room_is_listed_and_can_be_searched(rooms, published, tmp_path):
    client = visit(rooms, tmp_path)
    [listed] = client.get("/api/site").json()["rooms"]
    assert listed["id"] == published.id and listed["credit"] == "Someone, CC BY"
    base = f"/s/{published.id}"
    assert client.get(base).url.path == f"{base}/"
    assert client.get(f"{base}/").text == "index"  # the viewer
    described = client.get(f"{base}/api/scene").json()
    assert described["file"] == "scene.wsplat" and described["search"]
    assert described["credit_url"] == "https://a.example"
    found = client.get(f"{base}/api/search", params={"q": "red chair"}).json()
    offset = np.array(found["matches"][0]["centre"]) - OBJECTS[0].centre
    assert (np.abs(offset) <= np.array(OBJECTS[0].size) / 2 + 0.05).all()
    assert len(client.get(f"{base}/api/cameras.json").json()) == 24
    assert client.get(f"/api/rooms/{published.id}/preview.jpg").content[:2] == b"\xff\xd8"


def test_the_training_photos_are_not_published(rooms, published):
    files = {p.name for p in rooms.scene(published.id).root.rglob("*") if p.is_file()}
    assert files == {"scene.ply", "scene.wsplat", "wsplat-order.npy", "index.npz",
                     "cameras.json", "preview.jpg"}  # fmt: skip


def test_nobody_owns_a_published_room(rooms, published, tmp_path):
    client = visit(rooms, tmp_path)
    for secret in ("", "None", "null"):
        headers = {"X-Owner": secret}
        assert client.delete(f"/api/rooms/{published.id}", headers=headers).status_code == 403
    with pytest.raises(WorldScanError, match="https"):
        library.publish(rooms, rooms.scene(published.id), "x", "y", "javascript:alert(1)")


def test_an_upload_is_private_and_only_its_owner_can_manage_it(rooms, tmp_path):
    client = visit(rooms, tmp_path)
    room = upload(client)
    url = f"/api/rooms/{room['id']}"
    assert client.get("/api/site").json()["rooms"] == []
    assert client.get(url).json()["state"] == "queued"
    assert client.get(f"/s/{room['id']}/").text == "site"  # the progress
    assert room["owner"] not in (rooms.root / "rooms.db").read_bytes().decode("latin-1")
    rooms.update(room["id"], "waiting")
    stranger, owner = {"X-Owner": "wrong"}, {"X-Owner": room["owner"]}
    rooms.scene(room["id"]).bundle.write_bytes(b"photos")
    assert client.get(f"{url}/bundle.zip", headers=stranger).status_code == 403
    assert client.get(f"{url}/bundle.zip", headers=owner).content == b"photos"
    put = client.put(f"{url}/result", content=b"x", headers={**BINARY, **stranger})
    assert put.status_code == 403
    assert client.delete(url, headers=stranger).status_code == 403
    assert client.delete(url, headers=owner).status_code == 204
    assert client.get(url).status_code == 404
    assert not rooms.scene(room["id"]).root.exists()


def test_the_trained_scene_completes_the_room(rooms, scene, tmp_path):
    client = visit(rooms, tmp_path)
    room = upload(client)
    rooms.update(room["id"], "waiting")
    url, headers = f"/api/rooms/{room['id']}/result", {**BINARY, "X-Owner": room["owner"]}
    wrong = client.put(url, content=b"not a scene", headers=headers)
    assert wrong.status_code == 422 and "not a .ply" in wrong.json()["detail"]
    assert client.put(url, content=scene.ply.read_bytes(), headers=headers).status_code == 200
    assert client.put(url, content=b"again", headers=headers).status_code == 409
    assert rooms.get(room["id"]).state == "queued"


def _zip(path, compression=zipfile.ZIP_STORED, **parts) -> bytes:
    with zipfile.ZipFile(path, "w", compression) as archive:
        for name, body in parts.items():
            archive.writestr(name.replace("_", "."), body)
    return path.read_bytes()


def test_a_room_trained_elsewhere_can_be_searched(rooms, scene, tmp_path):
    client = visit(rooms, tmp_path)
    room = upload(client)
    rooms.update(room["id"], "waiting")
    home = rooms.scene(room["id"])
    shutil.copytree(scene.dataset, home.dataset)
    url, headers = f"/api/rooms/{room['id']}/result", {**BINARY, "X-Owner": room["owner"]}
    before = sorted(home.root.rglob("*"))
    ply, good = scene.ply.read_bytes(), load(scene.index)

    def index(**changes) -> bytes:
        save(tmp_path / "changed.npz", replace(good, **changes))
        return (tmp_path / "changed.npz").read_bytes()

    packed = tmp_path / "bad.zip"
    squeezed = io.BytesIO()
    np.savez_compressed(squeezed, features=good.features.numpy())
    for body, why in (
        (_zip(packed, scene_ply=ply), "incomplete"),
        (_zip(packed, scene_ply=ply, index_npz=b"x"), "damaged"),
        (_zip(packed, scene_ply=ply, index_npz=squeezed.getvalue()), "compressed"),
        (_zip(packed, scene_ply=ply, index_npz=index(features=good.features[1:])), "another scene"),
        (_zip(packed, scene_ply=ply, index_npz=index(best_camera=good.best_camera + 24)), "video"),
        (_zip(packed, scene_ply=ply, index_npz=index(basis=good.basis[:, 1:])), "damaged"),
        (_zip(packed, scene_ply=b"x", index_npz=index()), "not a .ply"),
        (_zip(packed, scene_ply=ply, index_npz=index())[:-30], "incomplete"),
    ):
        reply = client.put(url, content=body, headers=headers)
        assert reply.status_code == 422 and why in reply.json()["detail"], (why, reply.text)
        assert sorted(home.root.rglob("*")) == before
    result = bundle.pack_result(scene).read_bytes()
    assert client.put(url, content=result, headers=headers).status_code == 200
    rooms.update(room["id"], "ready")  # what the worker does without a graphics card
    assert client.get(f"/s/{room['id']}/api/scene").json()["search"]
    answer = client.get(f"/s/{room['id']}/api/search", params={"q": "blue table"}).json()
    bits = np.frombuffer(base64.b64decode(answer["highlight"]), np.uint8)
    marked = np.unpackbits(bits, bitorder="little")[:1200].nonzero()[0]
    assert len(marked) > 50 and (make_scene().labels[marked] == 1).all()  # only the table


def test_a_zip_cannot_grow_past_the_limit(rooms, tmp_path):
    client = visit(rooms, tmp_path, max_scene_bytes=10_000)
    room = upload(client)
    rooms.update(room["id"], "waiting")
    bomb = _zip(tmp_path / "b.zip", zipfile.ZIP_DEFLATED, scene_ply=bytes(10**6), index_npz=b"")
    assert len(bomb) < 10_000
    headers = {**BINARY, "X-Owner": room["owner"]}
    reply = client.put(f"/api/rooms/{room['id']}/result", content=bomb, headers=headers)
    assert reply.status_code == 422 and "too large" in reply.json()["detail"]


def test_bad_uploads_are_refused_and_leave_nothing(rooms, tmp_path):
    client = visit(rooms, tmp_path, max_video_bytes=10, uploads_per_hour=100)

    def status(body, headers=BINARY, title="Room"):
        params = {"title": title}
        return client.post("/api/rooms", params=params, content=body, headers=headers).status_code

    assert status(b"x" * 11) == 413
    assert status(iter([b"x" * 6, b"x" * 6])) == 413  # no announced length
    assert status(b"") == 422
    assert status(b"x", title="") == 422 and status(b"x", title="t" * 81) == 422
    assert status(b"x", headers={"content-type": "text/plain"}) == 415  # another web site
    assert list((rooms.root / "rooms").iterdir()) == []


def test_limits_on_the_number_of_requests(rooms, published, tmp_path):
    client = visit(rooms, tmp_path, uploads_per_hour=2, searches_per_minute=1)
    upload(client), upload(client)
    reply = client.post("/api/rooms", params={"title": "x"}, content=b"x", headers=BINARY)
    assert reply.status_code == 429 and int(reply.headers["retry-after"]) > 0
    search = f"/s/{published.id}/api/search?q=red+chair"
    assert [client.get(search).status_code for _ in range(2)] == [200, 429]
    assert client.get(f"/s/{published.id}/api/scene").status_code == 200
    for full in ({"max_rooms": 2}, {"max_queue": 2}, {"min_free_bytes": 2**62}):
        client = visit(rooms, tmp_path, **full)
        reply = client.post("/api/rooms", params={"title": "x"}, content=b"x", headers=BINARY)
        assert reply.status_code == 503


def test_uploads_can_be_turned_off(rooms, tmp_path):
    client = visit(rooms, tmp_path, uploads=False)
    assert client.get("/api/site").json()["uploads"] is False
    reply = client.post("/api/rooms", params={"title": "x"}, content=b"x", headers=BINARY)
    assert reply.status_code == 403


def test_unknown_addresses_and_other_hosts_are_refused(rooms, tmp_path):
    client = visit(rooms, tmp_path)
    for path in ("/api/rooms/nothing", "/s/nothing/", "/s/nothing/api/scene", "/s/..%2f..%2fx/"):
        assert client.get(path).status_code == 404, path
    page = client.get("/")
    assert page.headers["referrer-policy"] == "no-referrer"
    assert "default-src 'self'" in page.headers["content-security-policy"]
    assert client.get("/", headers={"host": "evil.example"}).status_code == 400
    named = visit(rooms, tmp_path, hosts=("rooms.example",))
    assert named.get("/", headers={"host": "rooms.example"}).status_code == 200


def _job(rooms: Library, body: bytes) -> str:
    room_id = library.new_id()
    rooms.video(room_id).parent.mkdir()
    rooms.video(room_id).write_bytes(body)
    rooms.add(room_id, "Room", "queued", owner="x")
    return room_id


@needs_ffmpeg
def test_a_failed_job_says_why_and_keeps_no_file(rooms):
    room_id = _job(rooms, b"this is not a video")
    Worker(rooms).work(room_id)
    room = rooms.get(room_id)
    assert room.state == "failed" and "not a video" in room.error
    assert str(rooms.root) not in room.error
    assert not rooms.scene(room_id).root.exists()


class Sleeper(Worker):
    """A step that never ends, in place of a frozen program."""

    def _process(self, room_id: str) -> str:
        self._step(room_id, "frames", "frames", "x", "--out", "y")
        return "ready"


@pytest.fixture
def frozen(monkeypatch):
    popen = library.subprocess.Popen

    def start(command, **options):
        if command[0] == sys.executable:
            command = [sys.executable, "-c", "import time; time.sleep(60)"]
        return popen(command, **options)

    monkeypatch.setattr(library.subprocess, "Popen", start)


def test_a_frozen_step_is_stopped(rooms, frozen):
    room_id = _job(rooms, b"x")
    start = time.monotonic()
    Sleeper(rooms, time_limit=0.5, poll=0.05).work(room_id)
    assert time.monotonic() - start < 20
    assert rooms.get(room_id).state == "failed" and "too long" in rooms.get(room_id).error


def test_a_room_can_be_deleted_while_it_is_made(rooms, frozen):
    room_id = _job(rooms, b"x")
    worker = Sleeper(rooms, poll=0.05)
    worker.start()
    try:
        while rooms.get(room_id).step is None:
            time.sleep(0.02)
        rooms.update(room_id, "deleting", only_from="working")
        deadline = time.monotonic() + 20
        while rooms.get(room_id) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert rooms.get(room_id) is None and not rooms.scene(room_id).root.exists()
    finally:
        worker.stop()


def test_a_job_interrupted_by_a_restart_starts_again(rooms, frozen):
    room_id = _job(rooms, b"x")
    worker = Sleeper(rooms, poll=0.05)
    worker.start()
    while rooms.get(room_id).step is None:
        time.sleep(0.02)
    worker.stop()
    assert rooms.get(room_id).state == "working" and rooms.video(room_id).exists()
    broken = rooms.root / "rooms" / "half"
    broken.mkdir()
    (broken / "upload.video.tmp").write_bytes(b"x")
    again = Sleeper(rooms, time_limit=0.1, poll=0.05)
    again.start()
    while rooms.get(room_id).state != "failed":
        time.sleep(0.02)
    again.stop()
    assert not broken.exists()


@needs_ffmpeg
def test_a_playlist_cannot_make_the_server_open_other_files(tmp_path):
    video = make_video(tmp_path / "secret.ts", [np.zeros((48, 64, 3), np.uint8)] * 20)
    playlist = tmp_path / "upload.video"
    playlist.write_text(
        f"#EXTM3U\n#EXT-X-TARGETDURATION:2\n#EXTINF:2,\n{video.as_posix()}\n#EXT-X-ENDLIST\n"
    )
    with pytest.raises(WorldScanError, match="not a video"):
        frames.probe(playlist)
    assert frames.probe(video).width == 64


@needs_ffmpeg
def test_long_videos_are_refused_early(tmp_path):
    video = make_video(tmp_path / "v.mp4", [np.zeros((48, 64, 3), np.uint8)] * 20)
    with pytest.raises(WorldScanError, match="maximum"):
        frames.run(video, SceneFolder(tmp_path / "s"), frames.FrameSettings(max_seconds=1))
    with pytest.raises(WorldScanError, match="too large"):
        frames.run(video, SceneFolder(tmp_path / "s"), frames.FrameSettings(max_pixels=1000))


@needs_ffmpeg
def test_the_worker_turns_a_video_into_a_bundle_and_deletes_the_video(rooms, tmp_path):
    images = [textured_room.draw(c) for c in textured_room.cameras(30, 400, 300)]
    video = make_video(tmp_path / "v.mp4", images)
    room_id = _job(rooms, video.read_bytes())
    Worker(rooms).work(room_id)
    room = rooms.get(room_id)
    assert room.state == "waiting", room.error
    files = {p.name for p in rooms.scene(room_id).root.iterdir()}
    assert files == {"bundle.zip", "dataset", "manifest.json", "preview.jpg"}


def test_the_example_room_is_installed_once_and_can_be_searched(rooms, scene, tmp_path):
    source = SceneFolder(tmp_path / "made")
    shutil.copytree(scene.root, source.root)
    (source.dataset / "images").mkdir()
    for camera in compress.read_cameras(source.dataset):
        cv2.imwrite(str(source.dataset / "images" / camera.name), np.zeros((60, 80, 3), np.uint8))
    compress.run(source)
    packed = tmp_path / "demo.zip"
    digest, warmed = demo.pack(source, packed), []

    wrong = demo.Demo(rooms, packed.as_uri(), "0" * 64)
    assert wrong.state == "downloading"
    wrong.run(warmed.append)
    assert wrong.state == "failed" and not warmed and rooms.public() == []
    assert list((rooms.root / "rooms").iterdir()) == []

    for _ in range(2):  # the second time, it is there already
        example = demo.Demo(rooms, packed.as_uri(), digest)
        example.run(warmed.append)
        packed.unlink(missing_ok=True)
        assert example.state == "ready"
    assert warmed == [demo.ID] * 2
    waiting = visit(rooms, tmp_path, demo=demo.Demo(rooms))  # not started
    assert waiting.get("/api/site").json()["demo"] == "ready"
    assert waiting.get(f"/s/{demo.ID}/api/search?q=blue+table").status_code == 503
    client = visit(rooms, tmp_path, demo=example)
    [listed] = client.get("/api/site").json()["rooms"]
    assert "CC BY 4.0" in listed["credit"]
    assert client.get(f"/api/rooms/{demo.ID}/preview.jpg").status_code == 200
    described = client.get(f"/s/{demo.ID}/api/scene").json()
    assert described["file"] == "scene.wsplat" and described["search"]
    assert client.get(f"/s/{demo.ID}/api/search?q=blue+table").json()["matches"]
