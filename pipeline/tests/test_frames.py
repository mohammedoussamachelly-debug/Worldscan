import os
import shutil
import subprocess

import cv2
import numpy as np
import pytest
import textured_room

from worldscan import frames
from worldscan.errors import WorldScanError
from worldscan.frames import FrameSettings, select
from worldscan.scene_folder import SceneFolder

needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None and "CI" not in os.environ, reason="ffmpeg is not installed"
)


def test_still_camera_gives_one_frame_per_position():
    moves = [0, 0, 0, 0.03, 0, 0, 0.03, 0]
    selection = select([5, 9, 5, 5, 5, 8, 7, 6], moves, FrameSettings())
    assert selection.chosen == [1, 5, 6]
    assert selection.duplicates == 5


def test_blurry_frame_is_dropped_when_nothing_better_is_near():
    sharp = [10.0] * 10
    sharp[4] = 2.0
    selection = select(sharp, [0.03] * 10, FrameSettings())
    assert 4 not in selection.chosen and selection.blurry == 1


def test_never_more_than_the_maximum():
    selection = select([1.0] * 500, [0.05] * 500, FrameSettings(max_frames=50))
    assert 45 <= len(selection.chosen) <= 50


def test_motion_measures_a_known_shift():
    image = cv2.cvtColor(textured_room.draw(textured_room.cameras(2)[0]), cv2.COLOR_RGB2GRAY)
    assert frames.motion(image, np.roll(image, 8, axis=1)) == pytest.approx(8 / 640, rel=0.05)
    assert frames.motion(image, image) < 1e-4


def make_video(path, images, fps=10):
    height, width = images[0].shape[:2]
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-pix_fmt", "yuv420p",
               str(path)]  # fmt: skip
    subprocess.run(command, input=b"".join(i.tobytes() for i in images), check=True)
    return path


@pytest.fixture(scope="module")
def room_images():
    return [textured_room.draw(c) for c in textured_room.cameras(60, 320, 240)]


@needs_ffmpeg
def test_video_to_frames(tmp_path, room_images):
    paused = room_images[:30] + [room_images[30]] * 20 + room_images[30:]
    paused[10] = cv2.GaussianBlur(paused[10], (0, 0), 6)
    scene = SceneFolder(tmp_path / "scene")
    result = frames.run(make_video(tmp_path / "v.mp4", paused), scene)
    assert result["examined"] == 80
    assert 20 <= result["selected"] <= 62 and result["duplicates"] >= 18
    assert len(list(scene.frames.iterdir())) == result["selected"]
    assert not list(scene.root.glob("candidates-*"))
    assert scene.manifest()["steps"]["frames"]["selected"] == result["selected"]


@needs_ffmpeg
def test_phone_rotation_is_applied(tmp_path, room_images):
    source = make_video(tmp_path / "v.mp4", room_images)
    rotated = tmp_path / "rotated.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-display_rotation", "90", "-i", str(source),
                    "-c", "copy", str(rotated)], check=True)  # fmt: skip
    scene = SceneFolder(tmp_path / "scene")
    frames.run(rotated, scene)
    assert cv2.imread(str(next(scene.frames.iterdir()))).shape == (320, 240, 3)


@needs_ffmpeg
@pytest.mark.parametrize("case", ["blurry", "still", "text"])
def test_bad_videos_give_clear_errors(tmp_path, room_images, case):
    video = tmp_path / "v.mp4"
    if case == "blurry":
        make_video(video, [cv2.GaussianBlur(i, (0, 0), 8) for i in room_images])
    elif case == "still":
        make_video(video, [room_images[0]] * 60)
    else:
        video.write_text("not a video")
    message = {"blurry": "too blurry", "still": "usable frames", "text": "not a video"}[case]
    with pytest.raises(WorldScanError, match=message):
        frames.run(video, SceneFolder(tmp_path / "scene"))


def test_missing_video(tmp_path):
    if shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg is not installed")
    with pytest.raises(WorldScanError, match="does not exist"):
        frames.run(tmp_path / "none.mp4", SceneFolder(tmp_path / "scene"))
