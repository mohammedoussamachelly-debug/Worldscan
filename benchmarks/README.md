# Benchmarks

No result has been published yet. Tables here will be generated from the JSON
files in `results/`, which the evaluation commands write.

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
