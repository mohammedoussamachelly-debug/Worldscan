"""The real web site on the synthetic room, for the browser test.

Two parts are replaced, because they need minutes or a large download: the video becomes the
synthetic room, and the text model only knows the names of its objects.
"""

import shutil
import sys
import tempfile
import time
from pathlib import Path

import torch
import uvicorn

from worldscan import bundle, dataset, index, library, server, synthetic
from worldscan.ply import write_ply
from worldscan.scene_folder import SceneFolder
from worldscan.site import SiteSettings, create_site

NAMES = [box.name for box in synthetic.OBJECTS]


class Clip:
    def texts(self, texts: list[str]) -> torch.Tensor:
        return torch.stack([torch.eye(5)[NAMES.index(t) if t in NAMES else 3] for t in texts])


def make_room(folder: Path) -> SceneFolder:
    scene, made = SceneFolder(folder), synthetic.make_scene()
    images = [torch.full((c.height, c.width, 3), 90, dtype=torch.uint8) for c in made.cameras]
    colours = torch.full_like(made.gaussians.means, 0.5)
    dataset.save(
        scene.dataset, dataset.Dataset(made.cameras, images, made.gaussians.means, colours)
    )
    scene.record("synthetic")
    write_ply(scene.ply, made.gaussians)
    labels = torch.where(made.labels < 0, 4, made.labels)
    index.save(
        scene.index, index.Index(torch.eye(5)[labels], torch.eye(5), torch.zeros(len(labels)))
    )
    return scene


class QuickWorker(library.Worker):
    def _process(self, room_id: str) -> str:
        scene, video = self.library.scene(room_id), self.library.video(room_id)
        if scene.ply.exists():
            return "ready"
        self.library.update(room_id, "working", step="cameras", only_from="working")
        time.sleep(3)  # long enough for the page to show it
        if video.read_bytes() == b"broken":
            raise library.WorldScanError("The video is too blurry.")
        shutil.copytree(room.dataset, scene.dataset)
        shutil.copy(room.manifest_path, scene.manifest_path)
        bundle.pack(scene)
        return "waiting"


(Path(__file__).parents[1] / "gpu/fixture").mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
    room = make_room(Path(folder) / "scene")
    rooms = library.Library(Path(folder) / "site")
    library.publish(rooms, room, "Synthetic room", "Made by code", "https://example.org/")
    # What the notebook would give, for the test that sends it back.
    shutil.copy(bundle.pack_result(room), Path(__file__).parents[1] / "gpu/fixture/result.zip")
    settings = SiteSettings(uploads=True, min_free_bytes=0)
    worker = QuickWorker(rooms, poll=0.2)
    app = create_site(rooms, server.VIEWER, settings, worker=worker, clip=Clip)
    uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]), log_level="warning")
