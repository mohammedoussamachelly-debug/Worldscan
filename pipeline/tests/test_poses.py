import cv2
import numpy as np
import pytest

import textured_room
from worldscan import dataset, poses
from worldscan.errors import WorldScanError
from worldscan.poses import PoseSettings, image_pairs
from worldscan.scene_folder import SceneFolder


def test_pairs_cover_neighbours_and_loops():
    names = [f"{i:03d}" for i in range(50)]
    pairs = image_pairs(names, PoseSettings(neighbours=3, loop_every=10))
    assert ("000", "003") in pairs and ("000", "004") not in pairs
    assert ("000", "040") in pairs
    assert len(pairs) == len(set(pairs)) == 3 * 50 - 6 + 10
    assert len(image_pairs(names, PoseSettings(exhaustive=True))) == 50 * 49 / 2


def aligned_errors(estimated: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Distances after the best rotation, scale and shift (Umeyama 1991)."""
    a, b = estimated - estimated.mean(0), truth - truth.mean(0)
    u, s, vt = np.linalg.svd(b.T @ a)
    sign = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    scale = np.trace(np.diag(s) @ sign) / (a**2).sum()
    return np.linalg.norm(scale * a @ (u @ sign @ vt).T - b, axis=1)


def test_cameras_of_a_known_room_are_recovered(tmp_path):
    truth = textured_room.cameras(24)
    images = tmp_path / "images"
    images.mkdir()
    for camera in truth:
        image = textured_room.draw(camera)[..., ::-1]
        cv2.imwrite(str(images / camera.name), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    scene = SceneFolder(tmp_path / "scene")
    result = poses.run(scene, images, PoseSettings(max_features=2048))
    assert result["registered"] == 24
    assert result["reprojection_error_px"] < 1.0

    data = dataset.load(scene.dataset)
    by_name = {c.name: c for c in truth}
    estimated = np.stack([c.centre.numpy() for c in data.cameras])
    expected = np.stack([by_name[c.name].centre.numpy() for c in data.cameras])
    errors = aligned_errors(estimated, expected)
    print(f"camera position error: median {np.median(errors) * 100:.2f} cm")
    assert np.median(errors) < 0.02 and errors.max() < 0.05  # metres, in a 4 m room
    assert data.cameras[0].fx / data.cameras[0].width == pytest.approx(460 / 640, rel=0.03)
    assert len(data.points) > 500 and 0 <= data.colours.min() and data.colours.max() <= 1
    assert data.test_indices == [0, 8, 16]
    assert not set(data.test_indices) & set(data.train_indices)


def test_finished_matching_is_reused_only_for_the_same_input(tmp_path, monkeypatch):
    for i in range(4):
        cv2.imwrite(str(tmp_path / f"{i}.jpg"), np.zeros((8, 8, 3), np.uint8))
    calls = []

    def match(database, *_):
        calls.append(database)
        database.touch()
        return 6

    def out_of_memory(*_):
        raise MemoryError

    monkeypatch.setattr(poses, "_match", match)
    monkeypatch.setattr(poses.pycolmap, "incremental_mapping", out_of_memory)
    scene = SceneFolder(tmp_path / "scene")
    for settings, expected in ((PoseSettings(), 1), (PoseSettings(), 1), (PoseSettings(seed=1), 2)):
        with pytest.raises(WorldScanError, match="matching is kept"):
            poses.run(scene, tmp_path, settings)
        assert len(calls) == expected


@pytest.mark.parametrize("found_at_last", [18, 5])
def test_all_pairs_are_tried_when_too_few_cameras_are_found(tmp_path, monkeypatch, found_at_last):
    for i in range(20):
        cv2.imwrite(str(tmp_path / f"{i:02d}.jpg"), np.zeros((8, 8, 3), np.uint8))
    tried, messages = [], []

    class Model:
        def num_reg_images(self):
            return found_at_last if tried[-1] else 4

        def num_points3D(self):
            return 100

        def compute_mean_reprojection_error(self):
            return 0.5

    def match(database, _images, _names, settings):
        tried.append(settings.exhaustive)
        database.touch()
        return 100

    monkeypatch.setattr(poses, "_match", match)
    monkeypatch.setattr(poses, "_export", lambda *_: None)
    monkeypatch.setattr(poses.pycolmap, "incremental_mapping", lambda *_: {0: Model()})
    scene = SceneFolder(tmp_path / "scene")
    if found_at_last == 18:
        assert poses.run(scene, tmp_path, log=messages.append)["registered"] == 18
        assert scene.manifest()["steps"]["poses"]["settings"]["exhaustive"] is True
    else:
        with pytest.raises(WorldScanError, match="5 of 20"):
            poses.run(scene, tmp_path, log=messages.append)
    assert tried == [False, True]
    assert len(messages) == 1 and "4 of 20" in messages[0]


def test_images_without_overlap_give_a_clear_error(tmp_path):
    rng = np.random.default_rng(0)
    for i in range(6):
        cv2.imwrite(str(tmp_path / f"{i}.jpg"), rng.integers(0, 255, (240, 320, 3), np.uint8))
    with pytest.raises(WorldScanError, match="Too few matches"):
        poses.run(SceneFolder(tmp_path / "scene"), tmp_path)
