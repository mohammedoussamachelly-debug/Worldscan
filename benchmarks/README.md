# Benchmarks

## Reconstruction

<!-- results:start -->
| Scene | Preset | Test size | PSNR (dB) | SSIM | LPIPS (VGG) | Gaussians | Training | Peak memory | `.ply` | GPU | Commit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| myroom | small | 566x755 | 28.62 | 0.943 | 0.222 | 300,000 | 5.7 min | 0.28 GiB | 49 MB | Tesla T4 | `f06c72c` |
| myroom | standard | 566x755 | 28.83 | 0.945 | 0.207 | 1,000,000 | 25.9 min | 1.14 GiB | 248 MB | Tesla T4 | `f06c72c` |
| room | small | 960x640 | 31.84 | 0.945 | 0.189 | 300,000 | 7.2 min | 0.34 GiB | 49 MB | Tesla T4 | `f06c72c` |
| room | standard | 1556x1037 | 32.78 | 0.946 | 0.214 | 1,000,000 | 53.4 min | 1.33 GiB | 248 MB | Tesla T4 | `f06c72c` |
<!-- results:end -->

One run of each preset on free Colab. `make_tables.py` writes this table from the
reports in `results/`, and CI checks that they agree.

- `room` is a public benchmark scene. `myroom` is a private 99-second video of a
  room, only 576x768 pixels, so its scores cannot be reproduced from this repository.
- On `room` the presets are tested at different image sizes, so their scores, LPIPS
  in particular, must not be compared with each other. On `myroom` both use the
  full size of the frames and can be compared.
- The default matching **failed** on `myroom`: it found cameras for 121 of 233 frames
  (52%, the minimum is 70%). These results use `worldscan poses --exhaustive`, which
  found 212 (91%). The other 21 frames are in neither the training nor the test images.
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

## Protocol

- Public scene: `room` from Mip-NeRF 360, at half size, as in the 3D Gaussian Splatting paper.
- Cameras are estimated by WorldScan from **all** images, then every 8th image is
  held out of training. The cameras supplied with the dataset are not used, so
  scores are not strictly comparable with published ones.
- PSNR, SSIM and LPIPS (VGG) are measured on the exported `.ply`, after rounding
  the renders to 8 bits.
- Training time excludes loading images and writing checkpoints.
