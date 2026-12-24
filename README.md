# WorldScan

Film a room with a phone, turn it into a 3D Gaussian Splatting scene, walk
through it in the browser, and search it with text ("red chair").

![Walking through a living room in the browser. A search for "guitar" flies to a small guitar on a shelf, and one for "bicycle" flies to a bicycle.](docs/demo.webp)

*The real viewer, recorded frame by frame. The room is made from 293 photos, not from a video.
Scene made from "berlin" of the [Zip-NeRF dataset](https://smerf-3d.github.io) (Google Research),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changed: turned into 3D Gaussians.*

> **Status: early development.** Reconstruction works on a public benchmark scene
> and on two videos: a sample phone video and a low-resolution video of a room
> ([measured results](benchmarks/README.md)). The browser viewer draws a
> room of one million Gaussians in about 11 ms per frame on a laptop RTX 4050.
> Text search found 13 of 13 test objects in one room, and wrongly found 2 of 13 that
> are not there. Compression makes the room above 21 times smaller
> (248 MB to 11.6 MB) for a loss of 0.14 dB.

## Roadmap

| Stage | Goal | Status |
|---|---|---|
| 1 | Phone video to 3D scene (COLMAP, gsplat) | Done |
| 2 | WebGPU viewer written from scratch | Done |
| 3 | Text search (SAM 2, OpenCLIP) | Done |
| 4 | Scene compression, shown while it loads | Done |
| 5 | Web site with gallery, uploads and private links | Done |

## Run the web site

With [Docker](https://docs.docker.com/get-started/get-docker/), and no graphics card:

```
docker compose -f docker/compose.yaml up --build
```

Open http://localhost:8000. The first start downloads an example room (390 MB) and the search
model (600 MB). The room appears first; search works a
few minutes later. Open the room, walk around, and search for "guitar" or "bicycle". If port 8000 is
taken, set the variable `PORT` to another one.

### Use your own room

This takes longer: training needs an NVIDIA GPU, which Google Colab lends for free, with limits.
You need a Google account and about 6 GB of free space on Google Drive.

1. Film a room for 30 to 90 seconds, walking slowly, with the lights on.
2. On the site, upload the video. When the cameras are found, download `bundle.zip`.
3. The first time only: run [the setup notebook](https://colab.research.google.com/github/mohammedoussamachelly-debug/Worldscan/blob/main/notebooks/00_gsplat_colab_test.ipynb)
   on Colab, with a T4 GPU.
4. In Google Drive, put `bundle.zip` in `worldscan/scenes/myroom/`.
5. Open [the training notebook](https://colab.research.google.com/github/mohammedoussamachelly-debug/Worldscan/blob/main/notebooks/01_train_colab.ipynb)
   on Colab, with a T4 GPU. Set `SCENE = "myroom"` and choose *Run all*. It trains the room and
   makes it searchable.
6. Download `result.zip` from the same Drive folder and add it on the page of your room.

An uploaded room is not listed. Whoever has its link can see it, and only the browser that
uploaded it can delete it. To put a finished scene folder in the public gallery:

```
docker run --rm -v worldscan_data:/data -v "/full/path/to/scene:/scene:ro" worldscan publish /scene --data /data --title "My room"
```

The site only listens on your own computer. Read [the limits](docs/architecture.md#the-web-site)
before opening it to others. Without Docker, use `worldscan serve --uploads` after the
installation described under "Search a scene".

## Walk through a scene

```
cd viewer
npm install
npm run dev
```

Open the address it prints and drop a `scene.ply` on the page, together with the
`dataset/cameras.json` of its scene folder to start where the video started. Files are
read by the browser and are not uploaded.

## Search a scene

Indexing needs an NVIDIA GPU; 6 GB is enough. Searching runs on the CPU. The models are
downloaded the first time. Install the CUDA build of PyTorch first, then:

```
pip install -e "pipeline[search]"
worldscan index scenes/myroom
cd viewer && npm install && npm run build && cd ..
worldscan view scenes/myroom
```

Open the address it prints and type what you are looking for. The scene folder needs its
`scene.ply` and `dataset/`. The server is only reachable from the same computer.

## Make a scene small

```
worldscan compress scenes/myroom
```

This writes `scene.wsplat` next to `scene.ply` and changes nothing else. The viewer opens
both, and `worldscan view` prefers the small one. It is drawn while it loads: the most
important Gaussians come first. An NVIDIA GPU makes this much faster but is not required.
The format is described in [docs/wsplat.md](docs/wsplat.md).

## Licence

[Apache-2.0](LICENSE)
