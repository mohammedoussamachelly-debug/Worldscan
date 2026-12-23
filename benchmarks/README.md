# Benchmarks

## Reconstruction

<!-- results:start -->
| Scene | Preset | Test size | PSNR (dB) | SSIM | LPIPS (VGG) | Gaussians | Training | Peak memory | `.ply` | GPU | Commit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| myroom | small | 566x755 | 28.62 | 0.943 | 0.222 | 300,000 | 5.7 min | 0.28 GiB | 49 MB | Tesla T4 | `f06c72c` |
| myroom | standard | 566x755 | 28.83 | 0.945 | 0.207 | 1,000,000 | 25.9 min | 1.14 GiB | 248 MB | Tesla T4 | `f06c72c` |
| pixel5-table | small | 960x720 | 30.73 | 0.917 | 0.294 | 300,000 | 11.0 min | 0.37 GiB | 49 MB | Tesla T4 | `f06c72c` |
| pixel5-table | standard | 1586x1189 | 27.01 | 0.890 | 0.331 | 1,000,000 | 90.1 min | 2.03 GiB | 248 MB | Tesla T4 | `f06c72c` |
| room | small | 960x640 | 31.84 | 0.945 | 0.189 | 300,000 | 7.2 min | 0.34 GiB | 49 MB | Tesla T4 | `f06c72c` |
| room | standard | 1556x1037 | 32.78 | 0.946 | 0.214 | 1,000,000 | 53.4 min | 1.33 GiB | 248 MB | Tesla T4 | `f06c72c` |
<!-- results:end -->

One run of each preset on free Colab. `make_tables.py` writes this table from the
reports in `results/`, and CI checks that they agree.

- `room` is a public benchmark scene. `myroom` is a private 99-second video of a
  room, only 576x768 pixels, so its scores cannot be reproduced from this repository.
- `pixel5-table` is a 13-second Pixel 5 video from the
  [Spectacular AI smartphone dataset](https://zenodo.org/records/10848124), which was
  recorded with motion blur and rolling shutter. WorldScan corrects neither. The
  default matching found cameras for all 100 frames.
- On `room` and `pixel5-table` the presets are tested at different image sizes, so
  their scores, LPIPS in particular, must not be compared directly. On `myroom` both
  use the full size of the frames and can be compared.
- On `pixel5-table`, `standard` scores 3.7 dB lower than `small`, unlike on the other
  scenes. The cause has not been established.
- The default matching **failed** on `myroom`: it found cameras for 121 of 233 frames
  (52%, the minimum is 70%). These results use `worldscan poses --exhaustive`, which
  found 212 (91%). The other 21 frames are in neither the training nor the test images.
  WorldScan now switches to this by itself when the default finds too few cameras.
- Peak memory is what PyTorch allocated for tensors. The GPU needs more than this
  in total, so it does not prove that a preset fits on a smaller GPU.

## Reproduce the reconstruction benchmark

```
python benchmarks/download_scene.py room
worldscan poses scenes/room --images data/mipnerf360/room/images
worldscan bundle scenes/room
```

Then follow `notebooks/01_train_colab.ipynb`, which trains, evaluates and prints
a report.

## Viewer

<!-- viewer:start -->
| Scene | Gaussians | Most visible | Size | Project (ms) | Sort (ms) | Draw (ms) | Total (ms) | 95% of frames under (ms) | GPU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| myroom, standard | 1,000,000 | 172,277 | 1920x1080 | 0.35 | 0.74 | 10.37 | 11.5 | 13.0 | NVIDIA GeForce RTX 4050 Laptop GPU |
<!-- viewer:end -->

GPU time per frame along the path of the video, seen through the lens of the viewer
(medians over 300 frames). 60 frames per second leave 16.7 ms per frame.

- This is the middle one of three runs, whose totals were 11.4, 11.5 and 11.9 ms.
- The laptop was plugged in and the GPU was kept busy for 3 seconds first. A GPU that was
  idle runs at a low clock speed, so the first frames of a movement are slower.
- `myroom` is private. To measure another scene, in `viewer/`:
  `SCENE_PLY=scene.ply CAMERAS=cameras.json npm run bench`.

## Protocol

- Public scene: `room` from Mip-NeRF 360, at half size, as in the 3D Gaussian Splatting paper.
- Cameras are estimated by WorldScan from **all** images, then every 8th image is
  held out of training. The cameras supplied with the dataset are not used, so
  scores are not strictly comparable with published ones.
- PSNR, SSIM and LPIPS (VGG) are measured on the exported `.ply`, after rounding
  the renders to 8 bits.
- Training time excludes loading images and writing checkpoints.
