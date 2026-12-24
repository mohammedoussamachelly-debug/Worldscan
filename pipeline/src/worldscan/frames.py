"""Choose good frames from a video: evenly spread over the camera's movement, and sharp.

Choosing by movement instead of by time removes near-duplicates when the phone
stands still, and keeps more frames when it moves fast.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from worldscan.errors import WorldScanError
from worldscan.scene_folder import SceneFolder

# Real video files only. ffmpeg also reads playlists, which can point to other files on this
# computer or to addresses on its network: a danger when the video comes from a stranger.
_SAFE_INPUT = ["-protocol_whitelist", "file", "-format_whitelist", "mov,matroska,webm,avi,mpegts"]
_HDR_TRANSFERS = {"smpte2084", "arib-std-b67"}
_HDR_TO_SDR = (
    "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
    "tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p"
)


@dataclass(frozen=True)
class FrameSettings:
    max_frames: int = 240
    min_frames: int = 20
    max_side: int = 1600  # pixels
    min_motion: float = 0.02  # between two frames, as a share of the image width
    min_relative_sharpness: float = 0.5  # compared with neighbouring frames
    max_seconds: float = 600
    max_pixels: int = 8192 * 4320  # of the video; protects the memory from false sizes
    min_sharpness: float = 15.0  # median over the video; not yet calibrated on real phones


@dataclass(frozen=True)
class VideoInfo:
    duration: float
    fps: float
    width: int
    height: int
    hdr: bool


def _tool(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise WorldScanError(
            f"{name} was not found. Install ffmpeg and open a new terminal "
            "(Windows: `winget install Gyan.FFmpeg`, Ubuntu: `sudo apt install ffmpeg`)."
        )
    return path


def probe(video: Path) -> VideoInfo:
    if not video.is_file():
        raise WorldScanError(f"{video} does not exist.")
    command = [_tool("ffprobe"), "-v", "error", *_SAFE_INPUT,
               "-select_streams", "v:0", "-of", "json",
               "-show_entries", "stream=width,height,avg_frame_rate,color_transfer,duration"
               ":format=duration", str(video.resolve())]  # fmt: skip
    result = subprocess.run(command, capture_output=True, text=True)
    data = json.loads(result.stdout or "{}") if result.returncode == 0 else {}
    if not data.get("streams"):
        raise WorldScanError(f"{video.name} is not a video that ffmpeg can read.")
    stream = data["streams"][0]
    duration = float(stream.get("duration") or data.get("format", {}).get("duration") or 0)
    numerator, _, denominator = stream["avg_frame_rate"].partition("/")
    fps = float(numerator) / float(denominator or 1) if float(denominator or 1) else 0.0
    if duration <= 0 or fps <= 0:
        raise WorldScanError(f"{video.name} has no usable duration or frame rate.")
    hdr = stream.get("color_transfer") in _HDR_TRANSFERS
    return VideoInfo(duration, fps, stream["width"], stream["height"], hdr)


def extract_candidates(video: Path, info: VideoInfo, out: Path, settings: FrameSettings) -> None:
    """Decode about four times more frames than needed. ffmpeg applies phone rotation itself."""
    wanted = 4 * settings.max_frames / info.duration
    fps = min(info.fps, max(2.0, min(wanted, 15.0)))
    side = settings.max_side
    filters = [
        f"fps={fps:.4f}",
        f"scale='if(gt(iw,ih),min({side},iw),-2)':'if(gt(iw,ih),-2,min({side},ih))'",
    ]
    if info.hdr:
        filters.append(_HDR_TO_SDR)
    command = [_tool("ffmpeg"), "-v", "error", "-nostdin", *_SAFE_INPUT,
               "-i", str(video.resolve()), "-map", "0:v:0", "-map_metadata", "-1",
               "-vf", ",".join(filters), "-q:v", "2",
               str(out / "%06d.jpg")]  # fmt: skip
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise WorldScanError(f"ffmpeg could not decode the video:\n{result.stderr[-1000:]}")


def _small_grey(path: Path, width: int = 640) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise WorldScanError(f"{path} is not a readable image.")
    height = round(image.shape[0] * width / image.shape[1])
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def sharpness(grey: np.ndarray) -> float:
    """Variance of the Laplacian: high when the image has crisp edges."""
    return float(cv2.Laplacian(grey, cv2.CV_64F).var())


def motion(previous: np.ndarray, current: np.ndarray) -> float:
    """Median movement of tracked corners, as a share of the image width."""
    corners = cv2.goodFeaturesToTrack(previous, 300, 0.01, 8)
    if corners is None:
        return 0.0
    moved, found, _ = cv2.calcOpticalFlowPyrLK(previous, current, corners, None)
    ok = found.ravel() == 1
    if ok.sum() < 20:
        return 0.1  # tracking was lost, so the camera moved a lot
    return float(np.median(np.linalg.norm((moved - corners)[ok], axis=-1))) / previous.shape[1]


@dataclass(frozen=True)
class Selection:
    chosen: list[int]
    duplicates: int
    blurry: int


def select(sharp: Sequence[float], moves: Sequence[float], settings: FrameSettings) -> Selection:
    """Pick the sharpest frame of each equal step of movement, then drop blurry picks.

    ``moves[i]`` is the movement between frames i - 1 and i.
    """
    values = np.asarray(sharp, dtype=float)
    travelled = np.cumsum(np.asarray(moves, dtype=float))
    step = max(settings.min_motion, travelled[-1] / settings.max_frames)
    bins = np.minimum((travelled / step).astype(int), settings.max_frames - 1)
    chosen, blurry = [], 0
    for value in np.unique(bins):
        members = np.flatnonzero(bins == value)
        best = int(members[values[members].argmax()])
        neighbours = values[max(0, best - 7) : best + 8]
        if values[best] < settings.min_relative_sharpness * np.median(neighbours):
            blurry += 1
        else:
            chosen.append(best)
    return Selection(chosen, len(values) - len(chosen) - blurry, blurry)


def run(video: Path, scene: SceneFolder, settings: FrameSettings | None = None) -> dict:
    settings = settings or FrameSettings()
    info = probe(video)
    if info.duration > settings.max_seconds:
        raise WorldScanError(
            f"The video lasts {info.duration / 60:.0f} minutes, the maximum is "
            f"{settings.max_seconds / 60:.0f}. 30 to 90 seconds are enough for a room."
        )
    if info.width * info.height > settings.max_pixels:
        raise WorldScanError(f"The video is too large: {info.width}x{info.height} pixels.")
    scene.root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scene.root, prefix="candidates-") as folder:
        extract_candidates(video, info, Path(folder), settings)
        paths = sorted(Path(folder).glob("*.jpg"))
        if not paths:
            raise WorldScanError(f"No frame could be decoded from {video.name}.")
        sharp, moves, previous = [], [], None
        for path in paths:
            grey = _small_grey(path)
            sharp.append(sharpness(grey))
            moves.append(0.0 if previous is None else motion(previous, grey))
            previous = grey

        median = float(np.median(sharp))
        if median < settings.min_sharpness:
            raise WorldScanError(
                f"The video is too blurry: median sharpness {median:.1f}, "
                f"minimum {settings.min_sharpness:.0f}. Film again with more light, move "
                "slowly, and keep the walls and furniture in focus."
            )
        selection = select(sharp, moves, settings)
        if len(selection.chosen) < settings.min_frames:
            raise WorldScanError(
                f"Only {len(selection.chosen)} usable frames, minimum {settings.min_frames} "
                f"({len(paths)} examined, {selection.duplicates} near-duplicates, "
                f"{selection.blurry} blurry). Walk around the room for 30 to 90 seconds "
                "instead of standing still, and move slowly."
            )
        if scene.frames.exists():
            shutil.rmtree(scene.frames)
        scene.frames.mkdir()
        for index, source in enumerate(selection.chosen):
            os.replace(paths[source], scene.frames / f"frame_{index:04d}.jpg")

    result = {
        "video": asdict(info),
        "settings": asdict(settings),
        "examined": len(paths),
        "selected": len(selection.chosen),
        "duplicates": selection.duplicates,
        "blurry": selection.blurry,
        "median_sharpness": round(median, 1),
    }
    scene.record("frames", **result)
    return result
