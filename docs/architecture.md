# Architecture

Status: stage 2 (viewer). Search and the web app do not exist yet.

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

## Conventions

- Cameras: x right, y down, z forward; world-to-camera matrices; the centre of the
  first pixel is (0.5, 0.5). Same as OpenCV and COLMAP.
- Quaternions: (w, x, y, z).
- `.ply`: binary little-endian, the property names used by the original 3D Gaussian
  Splatting files, scales as logarithms and opacities as logits.
