"""Run inside the container: upload a small video and wait until its cameras are found."""

import json
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, "/app/pipeline/tests")
import textured_room

SITE = "http://localhost:8000"
WIDTH, HEIGHT = 400, 300


def ask(path: str, method: str = "GET", body: bytes | None = None, **headers: str) -> dict:
    request = urllib.request.Request(SITE + path, body, headers, method=method)
    with urllib.request.urlopen(request) as reply:
        return json.loads(reply.read() or b"{}")


images = [textured_room.draw(c) for c in textured_room.cameras(30, WIDTH, HEIGHT)]
command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{WIDTH}x{HEIGHT}", "-r", "10", "-i", "-", "-pix_fmt", "yuv420p",
           "/tmp/room.mp4"]  # fmt: skip
subprocess.run(command, input=b"".join(i.tobytes() for i in images), check=True)
with open("/tmp/room.mp4", "rb") as file:
    video = file.read()
room = ask("/api/rooms?title=Check", "POST", video, **{"Content-Type": "application/octet-stream"})
start = time.monotonic()
while (status := ask(f"/api/rooms/{room['id']}"))["state"] in ("queued", "working"):
    if time.monotonic() - start > 600:
        break
    time.sleep(2)
print(f"{status} after {time.monotonic() - start:.0f} s")
ask(f"/api/rooms/{room['id']}", "DELETE", **{"X-Owner": room["owner"]})
sys.exit(status["state"] != "waiting")
