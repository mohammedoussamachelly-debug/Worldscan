"""Make a small scene, and the images that the viewer must reproduce.

The images come from the reference renderer of the pipeline, as 32-bit floats:
red, green, blue and coverage.
"""

import sys
from pathlib import Path

import torch

from worldscan import compress, synthetic
from worldscan.dataset import save_cameras
from worldscan.ply import write_ply
from worldscan.render import render_reference

folder = Path(sys.argv[1])
folder.mkdir(parents=True, exist_ok=True)
made = synthetic.make_scene(views=3, width=320, height=240)
gaussians = made.gaussians
rng = torch.Generator().manual_seed(1)
count = len(gaussians)
# Harder than the room itself: thin shapes, mixed opacities and all 16 colour coefficients.
gaussians.log_scales += 0.6 * torch.randn(count, 3, generator=rng)
gaussians.logit_opacities = 2.0 * torch.randn(count, generator=rng)
detail = 0.08 * torch.randn(count, 12, 3, generator=rng)
gaussians.sh = torch.cat([gaussians.sh, detail], dim=1)

write_ply(folder / "scene.ply", gaussians)
save_cameras(folder, made.cameras, gaussians.means, torch.zeros(count, 3))
weights = compress.importance(gaussians, made.cameras)
settings = compress.CompressSettings(codebook=300, first_layer=0.25)
data, _ = compress.compress(gaussians, weights, settings)
compress.write(folder / "scene.wsplat", data)
with torch.no_grad():
    for index, camera in enumerate(made.cameras):
        for name, scene in (("reference", gaussians), ("compact", compress.decode(data))):
            output = render_reference(scene, camera)
            image = torch.cat([output.rgb, output.alpha[..., None]], dim=-1)
            image.numpy().astype("<f4").tofile(folder / f"{name}_{index}.bin")
