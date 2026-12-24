"""Cut each image into regions with SAM 2, and describe regions and texts with OpenCLIP.

Both models are downloaded from Hugging Face at a fixed revision, as safetensors files,
which cannot run code when they are opened.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor

from worldscan.errors import WorldScanError

SAM_MODEL = "facebook/sam2.1-hiera-small"
SAM_REVISION = "ee5bba1d82bb8749febdf90f45e84b687142ba03"
CLIP_ARCHITECTURE = "ViT-B-16"
CLIP_MODEL = "laion/CLIP-ViT-B-16-laion2B-s34B-b88K"
CLIP_REVISION = "7288da5a0d6f0b51c4a2b27c624837a9236d0112"

MIN_QUALITY = 0.8  # SAM 2's own estimate of the overlap with the true region
MIN_STABILITY = 0.9  # overlap of the masks made with a stricter and a looser threshold
STABILITY_OFFSET = 1.0
DUPLICATE_OVERLAP = 0.7  # of two boxes
MIN_AREA = 0.0005  # of the image


def _missing(package: str) -> WorldScanError:
    return WorldScanError(f"{package} is missing. Run: pip install -e pipeline[search]")


class Segmenter:
    def __init__(self, device: str):
        try:
            from transformers import Sam2Model, Sam2Processor
        except ImportError as error:
            raise _missing("transformers") from error
        options = {"revision": SAM_REVISION}
        self.device = device
        self.dtype = torch.bfloat16 if device == "cuda" else torch.float32
        self.processor = Sam2Processor.from_pretrained(SAM_MODEL, **options)
        model = Sam2Model.from_pretrained(SAM_MODEL, use_safetensors=True, **options)
        self.model = model.to(device).eval()

    @torch.no_grad()
    def __call__(self, image: Tensor, side: int = 24, batch: int = 96) -> Tensor:
        """Masks [M, H, W], best first, found from a grid of side x side points."""
        from torchvision.ops import batched_nms, masks_to_boxes

        height, width = image.shape[:2]
        inputs = self.processor(images=image.cpu().numpy(), return_tensors="pt").to(self.device)
        ticks = (torch.arange(side) + 0.5) / side
        grid = torch.cartesian_prod(ticks * width, ticks * height)
        masks, quality = [], []
        with torch.autocast(self.device, self.dtype, enabled=self.device == "cuda"):
            embeddings = self.model.get_image_embeddings(inputs["pixel_values"])
            for points in grid.split(batch):
                prompt = self.processor(
                    input_points=[points[:, None].tolist()],
                    input_labels=[[[1]] * len(points)],
                    original_sizes=[[height, width]],
                    return_tensors="pt",
                ).to(self.device)
                out = self.model(
                    image_embeddings=embeddings,
                    input_points=prompt["input_points"],
                    input_labels=prompt["input_labels"],
                    multimask_output=True,
                )
                logits, scores = out.pred_masks.flatten(0, 2).float(), out.iou_scores.flatten()
                strict = (logits > STABILITY_OFFSET).sum((1, 2))
                loose = (logits > -STABILITY_OFFSET).sum((1, 2)).clamp_min(1)
                keep = (scores > MIN_QUALITY) & (strict / loose > MIN_STABILITY)
                masks.append(logits[keep])
                quality.append(scores[keep].float())
        masks, quality = torch.cat(masks), torch.cat(quality)
        small = masks > 0
        full = small.flatten(1).any(1)
        masks, small, quality = masks[full], small[full], quality[full]
        if not len(masks):
            return torch.zeros(0, height, width, dtype=torch.bool, device=self.device)
        group = torch.zeros(len(masks), device=self.device)
        best = batched_nms(masks_to_boxes(small), quality, group, DUPLICATE_OVERLAP)
        resized = torch.nn.functional.interpolate(
            masks[best][None], (height, width), mode="bilinear", align_corners=False
        )[0]
        resized = resized > 0
        return resized[resized.sum((1, 2)) >= MIN_AREA * height * width]


def flatten(masks: Tensor) -> Tensor:
    """One region per pixel [H, W], -1 where there is none. Small masks cover large ones."""
    regions = torch.full(masks.shape[1:], -1, device=masks.device)
    for index in masks.sum((1, 2)).argsort(descending=True).tolist():
        regions[masks[index]] = index
    return regions


class Patches(NamedTuple):
    regions: Tensor  # [H, W]
    features: Tensor  # [R, D]


class Clip:
    def __init__(self, device: str):
        try:
            import open_clip
            from huggingface_hub import hf_hub_download
        except ImportError as error:
            raise _missing("open_clip_torch") from error
        weights = hf_hub_download(CLIP_MODEL, "open_clip_model.safetensors", revision=CLIP_REVISION)
        model = open_clip.create_model(CLIP_ARCHITECTURE, pretrained=weights)
        self.model = model.to(device).eval()
        self.tokenizer = open_clip.get_tokenizer(CLIP_ARCHITECTURE)
        self.device = device
        self.mean = torch.tensor(open_clip.OPENAI_DATASET_MEAN, device=device)[:, None, None]
        self.std = torch.tensor(open_clip.OPENAI_DATASET_STD, device=device)[:, None, None]

    @torch.no_grad()
    def texts(self, texts: list[str]) -> Tensor:
        """Unit vectors [T, D], averaged over a few ways to write each text."""
        written = [form.format(text) for text in texts for form in ("{}", "a photo of a {}.")]
        found = self.model.encode_text(self.tokenizer(written).to(self.device), normalize=True)
        mean = found.reshape(len(texts), -1, found.shape[1]).mean(1)
        return torch.nn.functional.normalize(mean, dim=1)

    @torch.no_grad()
    def images(self, crops: Tensor, batch: int = 128) -> Tensor:
        """Unit vectors [B, D] of images [B, 3, 224, 224] in 0..1."""
        with torch.autocast(self.device, enabled=self.device == "cuda"):
            found = [
                self.model.encode_image((part - self.mean) / self.std, normalize=True)
                for part in crops.split(batch)
            ]
        return torch.cat(found).float()

    @torch.no_grad()
    def regions(self, image: Tensor, masks: Tensor) -> Tensor:
        """Unit vectors [M, D]: each region alone on grey, averaged with its surroundings."""
        from torchvision.ops import masks_to_boxes, roi_align

        if not len(masks):
            return torch.zeros(0, self.model.visual.output_dim, device=self.device)
        picture = image.to(self.device).permute(2, 0, 1).float() / 255
        boxes = masks_to_boxes(masks) + torch.tensor([0, 0, 1, 1], device=self.device)
        centre, size = (boxes[:, :2] + boxes[:, 2:]) / 2, (boxes[:, 2:] - boxes[:, :2])
        side = size.max(1).values[:, None].clamp_min(24)

        def crop(source: Tensor, part: slice, scale: float) -> Tensor:
            """Square crops. Outside the image, roi_align gives 0."""
            half = side[part] * scale / 2
            square = torch.cat([centre[part] - half, centre[part] + half], dim=1)
            return roi_align(source, list(square[:, None]), 224, sampling_ratio=2, aligned=True)

        alone, around, grey = [], [], 0.5
        for start in range(0, len(masks), 32):
            part = slice(start, start + 32)
            stack = (picture[None] - grey).expand(len(masks[part]), -1, -1, -1)
            alone.append(crop(stack * masks[part, None], part, 1.1) + grey)
            around.append(crop(stack, part, 1.5) + grey)
        mixed = self.images(torch.cat(alone)) + self.images(torch.cat(around))
        return torch.nn.functional.normalize(mixed, dim=1)

    @torch.no_grad()
    def patches(self, image: Tensor, size: int = 448) -> Patches:
        """The baseline, without SAM 2: one feature per 16x16 patch of the image.

        In the last layer each patch keeps its own value instead of looking at the others,
        which keeps the features local (Zhou et al. 2022, MaskCLIP).
        """
        visual = self.model.visual
        height, width = image.shape[:2]
        scale = size / min(height, width)
        rows, columns = round(height * scale / 16), round(width * scale / 16)
        picture = image.to(self.device).permute(2, 0, 1)[None].float() / 255
        picture = torch.nn.functional.interpolate(
            picture, (rows * 16, columns * 16), mode="bilinear", antialias=True
        )
        x = visual.conv1((picture[0] - self.mean)[None] / self.std).flatten(2).transpose(1, 2)
        old = visual.positional_embedding
        grid = round((len(old) - 1) ** 0.5)
        places = old[1:].T.reshape(1, -1, grid, grid)
        places = torch.nn.functional.interpolate(
            places, (rows, columns), mode="bicubic", align_corners=False
        )
        x = torch.cat([visual.class_embedding.expand(1, 1, -1), x], dim=1)
        x = visual.ln_pre(x + torch.cat([old[:1], places[0].flatten(1).T])[None])
        for block in visual.transformer.resblocks[:-1]:
            x = block(x)
        last = visual.transformer.resblocks[-1]
        weight, bias = last.attn.in_proj_weight.chunk(3)[2], last.attn.in_proj_bias.chunk(3)[2]
        x = last.attn.out_proj(torch.nn.functional.linear(last.ln_1(x), weight, bias))
        x = visual.ln_post(x[0, 1:]) @ visual.proj
        y = torch.arange(height, device=self.device) * rows // height
        z = torch.arange(width, device=self.device) * columns // width
        return Patches(y[:, None] * columns + z, torch.nn.functional.normalize(x, dim=1))
