import subprocess
import sys
import zipfile

import pytest

from worldscan import bundle
from worldscan.errors import WorldScanError
from worldscan.scene_folder import SceneFolder


def worldscan(*arguments) -> subprocess.CompletedProcess:
    command = [sys.executable, "-m", "worldscan.cli", *map(str, arguments)]
    return subprocess.run(command, capture_output=True, text=True, timeout=400)  # slow on battery


def test_synthetic_scene_from_start_to_metrics(tmp_path):
    scene, copy = tmp_path / "scene", tmp_path / "copy"
    for arguments in (
        ("synthetic", "--out", scene),
        ("train", scene, "--steps", 3, "--cpu"),
        ("evaluate", scene, "--no-lpips"),
        ("bundle", scene),
        ("unbundle", scene / "bundle.zip", "--out", copy),
    ):
        result = worldscan(*arguments)
        assert result.returncode == 0, result.stderr
    for name in ("scene.ply", "metrics.json", "manifest.json", "dataset/cameras.json"):
        assert (copy / name).read_bytes() == (scene / name).read_bytes()


def test_errors_are_one_clear_message(tmp_path):
    result = worldscan("train", tmp_path, "--cpu")
    assert result.returncode == 1
    assert result.stderr.startswith("Error:") and "worldscan poses" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize("name", ["../evil.txt", "/evil.txt", "C:/evil.txt", "a\\..\\evil.txt"])
def test_unsafe_bundles_are_refused(tmp_path, name):
    entry = zipfile.ZipInfo("x")
    entry.filename = name
    with zipfile.ZipFile(tmp_path / "b.zip", "w") as archive:
        archive.writestr(entry, "x")
    with pytest.raises(WorldScanError, match="Unsafe"):
        bundle.unpack(tmp_path / "b.zip", SceneFolder(tmp_path / "scene"))
