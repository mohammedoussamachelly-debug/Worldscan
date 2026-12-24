# Architecture

Status: all five stages work.

```
video.mp4
   |  frames     ffmpeg, sharpness, tracked movement          CPU
   v
frames/
   |  poses      COLMAP: features, matching, camera solving   CPU
   v
dataset/         undistorted images, cameras.json, points.npy
   |  train      gsplat, MCMC strategy, checkpoints           GPU (Colab)
   v
scene.ply
   |  evaluate   PSNR, SSIM, LPIPS on images held out         GPU (Colab)
   v
metrics.json

dataset/ + scene.ply
   |  compress   pruning, quantisation, codebook               GPU, or slowly CPU
   v
scene.wsplat     the same scene, small enough for the web

dataset/ + scene.ply
   |  index      SAM 2 regions, OpenCLIP features, lifting     GPU (6 GB is enough)
   v
index.npz        a feature and the best camera for each Gaussian
   |  view       local server: text to matches                CPU
   v
browser          highlight and fly to the object
```

## Main ideas

**The scene folder is the interface.** Each step reads files and writes files, and
records its settings, results and library versions in `manifest.json`. The CLI and
the Colab notebook call the same functions, and a step can be repeated alone.

**Two renderers, one signature.** gsplat is fast but needs an NVIDIA GPU. The
reference renderer in `render/reference.py` is slow, but runs anywhere and is
written directly from the published equations. It trains the synthetic scene in
the tests, and a GPU test checks that both give the same images.

**Frames are chosen by movement.** The movement of tracked points is summed over
the video and cut into equal steps. The sharpest frame of each step is kept.

**Loops are closed without extra downloads.** Every frame is matched with its next
10, and every 5th frame with all the other 5th frames, so a place seen again at
the end of the video is recognised. If fewer than 70% of the frames get a camera, all
pairs are matched instead, which is slower but connects more difficult videos.

**Memory is bounded.** The MCMC strategy moves useless Gaussians to better places
and never exceeds a fixed count.

**Interruptions are expected.** A checkpoint holds the parameters, the optimiser and
the random state, and is replaced in one operation. On the CPU, tests check that a
resumed run is bit-for-bit equal to an uninterrupted one.

## The viewer

Each frame, the GPU does everything; the page only sends the camera.

1. **Project** (`project.wgsl`): every Gaussian is projected to an ellipse. Those outside
   the image or too faint are dropped. Colour is computed for the viewing direction.
2. **Sort** (`sort.wgsl`): a radix sort orders them from far to near, one byte per pass.
   It avoids subgroups, which not all browsers have: lanes that hold the same digit find
   their order by counting bits in a shared mask.
3. **Draw** (`draw.wgsl`): one indirect draw call blends the ellipses.

The equations and constants are those of the Python reference renderer, and tests compare
the two images. Blending uses 16-bit floats, which darkens the image by up to about half
an 8-bit step; the tests also blend with 32-bit floats to show that the rest agrees.

On Windows, Chromium browsers ignore a page's request for the faster GPU. The viewer shows
the GPU it runs on. To change it, set the browser to "High performance" in the Windows
graphics settings.

## Text search

**Lifting needs no training.** SAM 2 cuts each training image into regions, and OpenCLIP
describes each region: alone on grey, averaged with a wider crop. The feature of a Gaussian
is the average over the regions it is seen in, weighted by how much it contributes to each
pixel. `lift.py` computes these weights as a list of (pixel, Gaussian) pairs sorted by
depth, and a test checks that they rebuild the image of the reference renderer.

**Features are small.** The 512 numbers of OpenCLIP are projected on the 64 directions that
matter most in the scene. The text is projected in the same way.

**The score is relative to the scene.** CLIP finds some similarity between any text and any
image. The score is the similarity of a Gaussian minus the average of the scene. If the best
200 Gaussians do not stand out enough, the answer is "not found".

**Objects are clusters.** The chosen Gaussians are grouped by position, and each group is one
match. While indexing, each Gaussian remembers the camera that shows it most; these vote for
the place to look from.

**The server is local.** `worldscan view` listens on 127.0.0.1 only. The browser gets one bit
per Gaussian to highlight, and the shader darkens the rest.

## Compression

The format is in [wsplat.md](wsplat.md) and the measurements in
[benchmarks](../benchmarks/README.md#compression).

**Pruning looks at the images.** The importance of a Gaussian is the sum of its weights over
all pixels of the training images, from the same exact lists as the lifting. The fewest
Gaussians that hold 99.9% of the total are kept. Test images are not used.

**Neighbours share their limits.** Positions, scales and base colours are whole numbers
between the lowest and highest value of a block of 256 neighbours.

**View-dependent colour is a codebook.** It takes 45 of the 59 numbers of a Gaussian. A
k-means, weighted by importance, finds 16,384 typical patterns, and each Gaussian stores
the number of one of them.

**The scene appears before it is complete.** The file is a list of layers, the most
important Gaussians first. A worker decodes each layer and the page draws what it has.

**Search still works.** The features belong to the Gaussians of `scene.ply`. The server
keeps the number that each Gaussian of `scene.wsplat` had there, and reorders the
highlight. It refuses to start when `scene.ply` is newer.

## The web site

`worldscan serve` shows many rooms. Each has its own address, `/s/<id>/`, with the same
viewer and the same requests as `worldscan view`.

**One table is the queue.** A SQLite table holds the rooms and their state. One worker thread
takes the oldest job and runs each step as a separate `worldscan` command, so a video that
crashes or freezes a step does not stop the site. A step is stopped after three hours. After a
restart, unfinished jobs start again.

**Without a GPU, a job pauses.** The site chooses the frames and finds the cameras, then waits
for the owner to train on Colab and send `result.zip` back: the scene and its search index.
Both are checked against each other and against the cameras of the room. Where gsplat is
installed, the site trains by itself.

**An example room comes with the site.** With `--demo`, the site downloads a finished room from a
GitHub release at the first start, checks its SHA-256, and loads the text model. This happens in
the background, and the site works without it when the download fails.

**A link is a key.** An id has 128 random bits. Uploaded rooms are never listed, search engines
are told to ignore them, and the browser does not send the address to other sites. The person
who uploads gets a second secret, of which only the hash is stored. It is needed to download
the photos, send the result or delete the room.

**Videos of homes are not kept.** The video is deleted once its frames are chosen, and with it
its sound, date and location. A failed job keeps no file. `publish` does not copy the photos,
except for one small preview.

**Uploads are not trusted.** ffmpeg may only read ordinary video files, not playlists, which
could point to other files or addresses. Size, duration, resolution, queue length, disk space
and requests per visitor are limited. The container has no administrator rights and can only
write to its data volume and to `/tmp`.

**What is missing for a public server.** HTTPS must come from a proxy in front of the site, and
the name of the site must be given with `--allow-host`. Behind a proxy or Docker, all visitors
can appear as one, so they share the request limits. There are no accounts: someone who clears
the browser's data can no longer delete their room. Rooms do not expire.

## Conventions

- Cameras: x right, y down, z forward; world-to-camera matrices; the centre of the
  first pixel is (0.5, 0.5). Same as OpenCV and COLMAP.
- Quaternions: (w, x, y, z).
- `.ply`: binary little-endian, the property names used by the original 3D Gaussian
  Splatting files, scales as logarithms and opacities as logits.
