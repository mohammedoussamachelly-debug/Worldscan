# Architecture

Status: stage 1 (video to 3D scene). The viewer, search and web app do not exist yet.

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

## Conventions

- Cameras: x right, y down, z forward; world-to-camera matrices; the centre of the
  first pixel is (0.5, 0.5). Same as OpenCV and COLMAP.
- Quaternions: (w, x, y, z).
- `.ply`: binary little-endian, the property names used by the original 3D Gaussian
  Splatting files, scales as logarithms and opacities as logits.
