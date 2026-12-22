# Benchmarks

## Reconstruction

<!-- results:start -->
| Scene | Preset | Test size | PSNR (dB) | SSIM | LPIPS (VGG) | Gaussians | Training | Peak memory | `.ply` | GPU | Commit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| room | small | 960x640 | 31.84 | 0.945 | 0.189 | 300,000 | 7.2 min | 0.34 GiB | 49 MB | Tesla T4 | `f06c72c` |
| room | standard | 1556x1037 | 32.78 | 0.946 | 0.214 | 1,000,000 | 53.4 min | 1.33 GiB | 248 MB | Tesla T4 | `f06c72c` |
<!-- results:end -->

One run of each preset on free Colab. `make_tables.py` writes this table from the
reports in `results/`, and CI checks that they agree.

- The presets are tested at different image sizes, so their scores, LPIPS in
  particular, must not be compared with each other.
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

- Scene: `room` from Mip-NeRF 360, at half size, as in the 3D Gaussian Splatting paper.
- Cameras are estimated by WorldScan from **all** images, then every 8th image is
  held out of training. The cameras supplied with the dataset are not used, so
  scores are not strictly comparable with published ones.
- PSNR, SSIM and LPIPS (VGG) are measured on the exported `.ply`, after rounding
  the renders to 8 bits.
- Training time excludes loading images and writing checkpoints.
