"""From a trained scene to an answer over HTTP, with a stand-in for the text model."""

import base64
import os
import shutil

import numpy as np
import pytest
import torch

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from worldscan import compress
from worldscan import index as indexes
from worldscan.dataset import save_cameras
from worldscan.errors import WorldScanError
from worldscan.index import Index
from worldscan.ply import write_ply
from worldscan.scene_folder import SceneFolder
from worldscan.search import Searcher, SearchSettings
from worldscan.server import create_app
from worldscan.synthetic import OBJECTS, make_scene

NAMES = [box.name for box in OBJECTS]


class FakeClip:
    """Knows the names of the objects. Any other text looks like the neutral words."""

    def texts(self, texts: list[str]) -> torch.Tensor:
        return torch.stack([torch.eye(5)[NAMES.index(t) if t in NAMES else 3] for t in texts])


@pytest.fixture(scope="module")
def scene(tmp_path_factory) -> SceneFolder:
    made = make_scene()
    folder = SceneFolder(tmp_path_factory.mktemp("room"))
    folder.dataset.mkdir()
    write_ply(folder.ply, made.gaussians)
    save_cameras(folder.dataset, made.cameras, torch.zeros(1, 3), torch.zeros(1, 3))
    labels = torch.where(made.labels < 0, 4, made.labels)
    indexes.save(folder.index, Index(torch.eye(5)[labels], torch.eye(5), torch.zeros(len(labels))))
    return folder


@pytest.fixture(scope="module")
def client(scene) -> TestClient:
    searcher = Searcher(scene, SearchSettings(cell=0.08), FakeClip())
    return TestClient(create_app(scene, searcher, None), base_url="http://localhost")


def test_an_object_is_found_and_its_gaussians_are_marked(client):
    answer = client.get("/api/search", params={"q": "blue table"}).json()
    [match] = answer["matches"]
    assert np.abs(np.array(match["centre"]) - OBJECTS[1].centre).max() < 0.1
    bits = np.frombuffer(base64.b64decode(answer["highlight"]), np.uint8)
    marked = np.unpackbits(bits, bitorder="little")[:1200].nonzero()[0]
    assert set(marked) <= set((make_scene().labels == 1).nonzero()[:, 0].tolist())
    assert len(marked) == match["gaussians"]


def test_an_absent_object_gives_no_match(client):
    answer = client.get("/api/search", params={"q": "piano"}).json()
    assert answer["matches"] == [] and answer["highlight"] == ""


def test_the_scene_files_are_served(client, scene):
    assert client.get("/api/scene").json() == {
        "name": scene.root.name,
        "file": "scene.ply",
        "search": True,
    }
    assert client.get("/api/scene.ply").content == scene.ply.read_bytes()
    assert len(client.get("/api/cameras.json").json()) == 24


def test_bad_queries_and_other_hosts_are_refused(client):
    assert client.get("/api/search", params={"q": ""}).status_code == 422
    assert client.get("/api/search", params={"q": "a" * 201}).status_code == 422
    assert client.get("/api/scene", headers={"host": "evil.example"}).status_code == 400


def test_a_scene_without_an_index_can_still_be_viewed(scene):
    client = TestClient(create_app(scene, None, None), base_url="http://localhost")
    assert client.get("/api/scene").json()["search"] is False
    assert client.get("/api/search", params={"q": "chair"}).status_code == 404


def test_an_index_of_another_scene_is_refused(scene, tmp_path):
    other = SceneFolder(tmp_path)
    write_ply(other.ply, make_scene(count=80).gaussians)
    other.index.write_bytes(scene.index.read_bytes())
    with pytest.raises(WorldScanError, match="another scene"):
        Searcher(other, clip=FakeClip())


def test_a_compact_scene_is_served_and_its_highlight_follows_its_order(scene, tmp_path):
    folder = SceneFolder(tmp_path)
    shutil.copytree(scene.root, tmp_path, dirs_exist_ok=True)
    result = compress.run(folder)
    searcher = Searcher(folder, SearchSettings(cell=0.08), FakeClip())
    client = TestClient(create_app(folder, searcher, None), base_url="http://localhost")
    assert client.get("/api/scene").json()["file"] == "scene.wsplat"
    decoded = compress.decode(client.get("/api/scene.wsplat").content)
    assert len(decoded) == result["gaussians"]
    answer = client.get("/api/search", params={"q": "red chair"}).json()
    bits = np.frombuffer(base64.b64decode(answer["highlight"]), np.uint8)
    marked = np.unpackbits(bits, bitorder="little")[: len(decoded)].astype(bool)
    distance = (decoded.means[marked] - torch.tensor(OBJECTS[0].centre)).abs().amax(0)
    assert marked.sum() > 20
    assert (distance <= torch.tensor(OBJECTS[0].size) / 2 + 0.01).all()
    later = folder.compact.stat().st_mtime + 10
    os.utime(folder.ply, (later, later))
    with pytest.raises(WorldScanError, match="newer"):
        create_app(folder, searcher, None)
