"""The main command on a video of the textured room, up to the file that Colab needs."""

import os
import shutil
import zipfile

import pytest
from test_cli import worldscan
from test_frames import make_video

import textured_room
from worldscan.render.gsplat_backend import gsplat_available


@pytest.mark.skipif(shutil.which("ffmpeg") is None and "CI" not in os.environ, reason="no ffmpeg")
@pytest.mark.skipif(gsplat_available(), reason="would start a full training")
def test_reconstruct_makes_a_bundle_without_a_gpu(tmp_path):
    images = [textured_room.draw(c) for c in textured_room.cameras(30, 400, 300)]
    video = make_video(tmp_path / "room video.mp4", images)
    result = worldscan("reconstruct", video, "--out", tmp_path / "scene")
    assert result.returncode == 0, result.stderr[-2000:]
    assert "01_train_colab.ipynb" in result.stdout
    with zipfile.ZipFile(tmp_path / "scene" / "bundle.zip") as archive:
        names = archive.namelist()
    assert {"manifest.json", "dataset/cameras.json", "dataset/points.npy"} <= set(names)
    assert sum(name.startswith("dataset/images/") for name in names) >= 20
