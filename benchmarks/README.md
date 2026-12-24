# Benchmarks

## Reconstruction

<!-- results:start -->
| Scene | Preset | Test size | PSNR (dB) | SSIM | LPIPS (VGG) | Gaussians | Training | Peak memory | `.ply` | GPU | Commit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| berlin-living | small | 960x547 | 26.80 | 0.888 | 0.285 | 300,000 | 6.3 min | 0.33 GiB | 49 MB | Tesla T4 | `a81ce06` |
| berlin-living | standard | 1600x911 | 27.23 | 0.895 | 0.313 | 1,000,000 | 45.9 min | 1.37 GiB | 248 MB | Tesla T4 | `a81ce06` |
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
- `berlin-living` is the public demo: 293 sharp photos of one room, from the Zip-NeRF scene
  `berlin` (CC BY 4.0). Cameras were found for 292.
- `pixel5-table` is a 13-second Pixel 5 video from the
  [Spectacular AI smartphone dataset](https://zenodo.org/records/10848124), which was
  recorded with motion blur and rolling shutter. WorldScan corrects neither. The
  default matching found cameras for all 100 frames.
- On `berlin-living`, `room` and `pixel5-table` the presets are tested at different image sizes, so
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

## Text search

<!-- search:start -->
| Scene | Method | Queries | Right place in the image | Right object first | Present: found | Absent: refused |
| --- | --- | --- | --- | --- | --- | --- |
| myroom | SAM 2 regions | test | 80/81 (93-100%) | 12/13 (67-99%) | 13/13 (77-100%) | 11/13 (58-96%) |
| myroom | SAM 2 regions | calibration | 61/70 (77-93%) | 7/10 (40-89%) | 10/10 (72-100%) | 10/10 (72-100%) |
| myroom | CLIP patches (baseline) | test | 74/81 (83-96%) | 9/13 (42-87%) | 9/13 (42-87%) | 11/13 (58-96%) |
| myroom | CLIP patches (baseline) | calibration | 61/70 (77-93%) | 7/10 (40-89%) | 9/10 (60-98%) | 8/10 (49-94%) |
<!-- search:end -->

In brackets: 95% confidence intervals. They are wide because there are few queries, and
those of the first column are too narrow, because several images show the same object.

- **Right place in the image**: in images that were not used to build the index, the
  highest score falls inside a box drawn around the object.
- **Right object first**: the point that the viewer flies to is inside the box in most of
  these images.
- **Present: found**, **Absent: refused**: whether the object is said to be in the scene.
- The score, its threshold and the other settings were chosen on the `calibration`
  queries. The `test` queries are different objects and were run once, after that. Each
  method has its own threshold, chosen in the same way.
- Both methods use the same OpenCLIP model, images and lifting. The baseline gives each
  16x16 patch its own feature instead of using SAM 2.
- This is **one room**, with 151 labels over 27 images. The queries and the boxes were
  written with an AI assistant. The scene and its labels are private.
- The two absent objects that the SAM 2 method wrongly finds are "skateboard" and "vase".

Indexing `myroom` (1 million Gaussians, 100 images) took about 4 minutes on a laptop RTX
4050 with 6 GB, mostly in SAM 2. A search takes about 0.6 seconds on the CPU.

To measure another scene: `python benchmarks/search.py SCENE_FOLDER LABELS.json --name NAME`.

## Compression

Size against quality. "Smaller" compares with the `.ply` file. The default keeps 99.9%.

<!-- compression-curve:start -->
| Scene | Version | Gaussians | Size | Smaller | PSNR (dB) | SSIM |
| --- | --- | --- | --- | --- | --- | --- |
| berlin-living | keep 99.99% of the contributions | 673,588 | 12.6 MB | 19.7x | 27.06 | 0.892 |
| berlin-living | keep 99.9% of the contributions | 615,103 | 11.6 MB | 21.4x | 27.06 | 0.892 |
| berlin-living | keep 99.5% of the contributions | 520,310 | 9.9 MB | 25.0x | 26.98 | 0.890 |
| berlin-living | keep 99% of the contributions | 456,722 | 8.8 MB | 28.1x | 26.86 | 0.887 |
| berlin-living | keep 97% of the contributions | 324,461 | 6.5 MB | 38.4x | 26.33 | 0.877 |
| berlin-living | keep 95% of the contributions | 252,872 | 5.2 MB | 48.1x | 25.81 | 0.866 |
| myroom | keep 99.99% of the contributions | 305,644 | 6.1 MB | 40.9x | 28.71 | 0.944 |
| myroom | keep 99.9% of the contributions | 258,868 | 5.2 MB | 47.4x | 28.69 | 0.944 |
| myroom | keep 99.5% of the contributions | 204,283 | 4.3 MB | 58.1x | 28.62 | 0.943 |
| myroom | keep 99% of the contributions | 173,131 | 3.7 MB | 66.6x | 28.46 | 0.941 |
| myroom | keep 97% of the contributions | 115,530 | 2.7 MB | 92.2x | 27.90 | 0.932 |
| myroom | keep 95% of the contributions | 87,328 | 2.2 MB | 113.9x | 27.23 | 0.924 |
<!-- compression-curve:end -->

Each technique alone, then all of them except one:

<!-- compression-ablation:start -->
| Scene | Version | Gaussians | Size | Smaller | PSNR (dB) | SSIM |
| --- | --- | --- | --- | --- | --- | --- |
| berlin-living | none | 1,000,000 | 236.0 MB | 1.1x | 27.20 | 0.895 |
| berlin-living | only prune | 615,103 | 145.2 MB | 1.7x | 27.19 | 0.895 |
| berlin-living | only order | 1,000,000 | 236.0 MB | 1.1x | 27.20 | 0.895 |
| berlin-living | only quantise | 1,000,000 | 63.7 MB | 3.9x | 26.69 | 0.879 |
| berlin-living | only codebook | 1,000,000 | 60.9 MB | 4.1x | 27.08 | 0.892 |
| berlin-living | only gzip | 1,000,000 | 204.2 MB | 1.2x | 27.20 | 0.895 |
| berlin-living | without prune | 1,000,000 | 18.6 MB | 13.4x | 27.08 | 0.892 |
| berlin-living | without order | 615,103 | 11.8 MB | 21.1x | 27.06 | 0.892 |
| berlin-living | without quantise | 615,103 | 30.3 MB | 8.2x | 27.07 | 0.892 |
| berlin-living | without codebook | 615,103 | 35.6 MB | 7.0x | 27.18 | 0.895 |
| berlin-living | without gzip | 615,103 | 12.6 MB | 19.7x | 27.06 | 0.892 |
| berlin-living | all | 615,103 | 11.6 MB | 21.4x | 27.06 | 0.892 |
| myroom | none | 1,000,000 | 236.0 MB | 1.1x | 28.84 | 0.946 |
| myroom | only prune | 258,868 | 61.1 MB | 4.1x | 28.83 | 0.946 |
| myroom | only order | 1,000,000 | 236.0 MB | 1.1x | 28.84 | 0.946 |
| myroom | only quantise | 1,000,000 | 63.7 MB | 3.9x | 28.74 | 0.944 |
| myroom | only codebook | 1,000,000 | 60.9 MB | 4.1x | 28.74 | 0.944 |
| myroom | only gzip | 1,000,000 | 202.0 MB | 1.2x | 28.84 | 0.946 |
| myroom | without prune | 1,000,000 | 18.3 MB | 13.6x | 28.73 | 0.944 |
| myroom | without order | 258,868 | 5.2 MB | 47.2x | 28.73 | 0.944 |
| myroom | without quantise | 258,868 | 14.4 MB | 17.2x | 28.73 | 0.944 |
| myroom | without codebook | 258,868 | 15.6 MB | 15.8x | 28.82 | 0.945 |
| myroom | without gzip | 258,868 | 5.7 MB | 43.3x | 28.71 | 0.944 |
| myroom | all | 258,868 | 5.2 MB | 47.5x | 28.71 | 0.944 |
<!-- compression-ablation:end -->

What can be drawn after each part of the default file has arrived:

<!-- compression-loading:start -->
| Scene | Version | Gaussians | Size | Smaller | PSNR (dB) | SSIM |
| --- | --- | --- | --- | --- | --- | --- |
| berlin-living | part of the file | 92,160 | 2.2 MB | 110.3x | 22.91 | 0.808 |
| berlin-living | part of the file | 276,480 | 5.6 MB | 44.4x | 26.01 | 0.870 |
| berlin-living | part of the file | 615,103 | 11.6 MB | 21.4x | 27.06 | 0.892 |
| myroom | part of the file | 38,912 | 1.3 MB | 191.6x | 24.74 | 0.887 |
| myroom | part of the file | 116,736 | 2.7 MB | 91.7x | 27.90 | 0.933 |
| myroom | part of the file | 258,868 | 5.2 MB | 47.4x | 28.69 | 0.944 |
<!-- compression-loading:end -->

- Quality is measured on test images, which neither training nor pruning used: all 27 of
  `myroom`, and 13 of the 37 of `berlin-living`, evenly spread, to save time.
- The images are drawn by WorldScan's own renderer at full precision, so the scores differ a
  little from those of the first table.
- "none" is smaller than the `.ply` file because that format also stores empty normals.
- The sharp room keeps 615,103 Gaussians and the blurry one 258,868, so it shrinks less: 21
  times instead of 47. The loss is about the same, 0.14 and 0.15 dB.
- Spatial ordering makes the file less than 2% smaller. Without it, blocks are not made of
  neighbours: on `berlin-living`, quantisation alone loses 0.5 dB, and nearly nothing in
  "without codebook", where the blocks are ordered.
- Differences of about 0.03 dB between the versions with a codebook are not meaningful:
  the k-means starts from random entries.
- These are two rooms. `myroom` is private and comes from a blurry video.

To measure another scene: `python benchmarks/compression.py SCENE_FOLDER --name NAME`.

## Protocol

- Public scene: `room` from Mip-NeRF 360, at half size, as in the 3D Gaussian Splatting paper.
- Cameras are estimated by WorldScan from **all** images, then every 8th image is
  held out of training. The cameras supplied with the dataset are not used, so
  scores are not strictly comparable with published ones.
- PSNR, SSIM and LPIPS (VGG) are measured on the exported `.ply`, after rounding
  the renders to 8 bits.
- Training time excludes loading images and writing checkpoints.
