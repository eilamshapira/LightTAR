"""The frozen image encoder (DINOv3 ViT-S/16 by default): image loading and one encoder pass per image column that
returns the CLS token of chosen layers and the token states of one layer. The encoder is never trained.

Images are loaded as RGB and shrunk to at most 512 pixels on their longest side, then passed through the checkpoint's
image processor (for the DINOv3 checkpoints, its operations in plain torch: DINOv3Pixels). hidden_states[l][:, 0] is
the CLS token after transformer layer l, before the final layer norm (layer 0 is the patch embedding). The token
states of a layer are its CLS token followed by its patch tokens; the register tokens are left out."""

from __future__ import annotations

import io
import json
import os
from collections.abc import Sequence

import numpy as np
import torch

IMAGE_MODEL_NAME = "facebook/dinov3-vits16-pretrain-lvd1689m"
MAX_IMAGE_SIZE = 512  # longest side after loading (thumbnail, LANCZOS)
BATCH_SIZE = 64
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
DINOV3_PROCESSORS = ("DINOv3ViTImageProcessor", "DINOv3ViTImageProcessorFast")

_LOADED: dict = {}


def _missing(v) -> bool:
    if v is None:
        return True
    if isinstance(v, str):
        return v == ""
    try:
        import pandas as pd

        return bool(pd.isna(v))
    except (TypeError, ValueError):
        return False


def unique_images(values: Sequence, image_folder: str | None, column: str) -> tuple[list, np.ndarray]:
    """(distinct images: resolved paths or PIL images, each row's position among them). Paths (str, bytes or
    os.PathLike) are joined to image_folder when it is given; a missing value raises."""
    items, seen, uid = [], {}, np.empty(len(values), dtype=np.int64)
    for i, v in enumerate(values):
        if _missing(v):
            raise ValueError(f"image column {column!r} has a missing value (row {i}); fill or drop those rows")
        if isinstance(v, bytes):
            v = v.decode("utf-8")
        if isinstance(v, os.PathLike):
            v = os.fspath(v)
        if isinstance(v, str):
            key = item = os.path.join(image_folder, v) if image_folder is not None else v
        else:  # a PIL image
            key, item = ("image", id(v)), v
        j = seen.get(key)
        if j is None:
            j = seen[key] = len(items)
            items.append(item)
        uid[i] = j
    return items, uid


class DINOv3Pixels:
    """The DINOv3 checkpoints' image processor in plain torch (theirs needs torchvision): each image rescaled to [0, 1],
    resized (bilinear, antialiased) to the checkpoint's size and normalised; the processor's operations, in its order,
    on float32, so the same pixel values."""

    def __init__(self, config: dict):
        size = config.get("size") or {"height": 224, "width": 224}
        self.size = (int(size["height"]), int(size["width"]))
        self.scale = float(config.get("rescale_factor") or 1 / 255)
        self.mean = torch.tensor(config.get("image_mean") or IMAGENET_MEAN, dtype=torch.float32).view(-1, 1, 1)
        self.std = torch.tensor(config.get("image_std") or IMAGENET_STD, dtype=torch.float32).view(-1, 1, 1)

    @staticmethod
    def handles(config: dict) -> bool:
        """Whether a checkpoint's processor config is one these operations reproduce."""
        return (
            config.get("image_processor_type") in DINOV3_PROCESSORS
            and config.get("resample", 2) == 2  # bilinear
            and set(config.get("size") or {"height": 224, "width": 224}) == {"height", "width"}
            and all(config.get(k, True) is not False for k in ("do_resize", "do_rescale", "do_normalize"))
            and not config.get("do_center_crop")
        )

    def __call__(self, images: Sequence) -> torch.Tensor:
        """(n, 3, height, width) float32 pixel values of RGB PIL images."""
        out = []
        for img in images:
            x = torch.from_numpy(np.array(img)).permute(2, 0, 1)[None] * self.scale
            if tuple(x.shape[-2:]) != self.size:
                x = torch.nn.functional.interpolate(
                    x, size=self.size, mode="bilinear", align_corners=False, antialias=True
                )
            out.append((x - self.mean) / self.std)
        return torch.cat(out)


def image_processor(model_name: str):
    """images -> (n, 3, height, width) pixel values: the checkpoint's image processor, or for the DINOv3 checkpoints
    its operations in plain torch (DINOv3Pixels: no torchvision needed)."""
    from transformers.utils import cached_file

    from ._encoder import cached_or_fetched

    with open(cached_or_fetched(cached_file, model_name, filename="preprocessor_config.json")) as f:
        config = json.load(f)
    if DINOv3Pixels.handles(config):
        return DINOv3Pixels(config)
    try:
        from transformers import AutoImageProcessor

        proc = cached_or_fetched(AutoImageProcessor.from_pretrained, model_name)
    except ImportError as e:
        raise ImportError(f"the image processor of {model_name} needs torchvision (the same build as torch)") from e
    return lambda images: proc(images=list(images), return_tensors="pt")["pixel_values"]


def load_image(item):
    """An RGB PIL image, at most MAX_IMAGE_SIZE pixels on its longest side (a new image; the input is not changed).
    A grayscale image is shrunk before it is copied to three channels: the same pixels as shrinking the RGB copy
    (resampling is per channel), at a third of the cost."""
    from PIL import Image

    own = isinstance(item, str)
    if own:
        with open(item, "rb") as f:
            item = Image.open(io.BytesIO(f.read()))
            item.load()  # decoded in full (thumbnail on an image not decoded yet would decode a JPEG at a lower scale)
    img = item.convert("RGBA") if item.mode == "P" else item
    if img.mode == "L":
        if max(img.size) > MAX_IMAGE_SIZE:
            img = img if own else img.copy()
            img.thumbnail((MAX_IMAGE_SIZE, MAX_IMAGE_SIZE), Image.Resampling.LANCZOS)
        return img.convert("RGB")
    img = img.convert("RGB")
    if max(img.size) > MAX_IMAGE_SIZE:
        img.thumbnail((MAX_IMAGE_SIZE, MAX_IMAGE_SIZE), Image.Resampling.LANCZOS)
    return img


class FrozenImageEncoder:
    """The checkpoint and its image processor in eval mode, read once per process and device. n_layers: a model with
    only the first n_layers transformer layers, loaded as its own model from the same checkpoint (its hidden states
    are the full model's)."""

    def __init__(self, model_name: str, device: torch.device, n_layers: int | None = None):
        self.model_name, self.device, self.n_layers = model_name, device, n_layers

    def _from_pretrained(self, **kw):
        from transformers import AutoModel
        from transformers.utils import logging as hf_logging

        level = hf_logging.get_verbosity()
        hf_logging.set_verbosity_error()  # a cut model ignores the upper layers' weights: expected, not worth a warning
        try:
            model = AutoModel.from_pretrained(self.model_name, **kw).to(self.device).eval()
        finally:
            hf_logging.set_verbosity(level)
        for p in model.parameters():
            p.requires_grad_(False)
        return model

    def load(self):
        key = ("image", self.model_name, str(self.device))
        if key not in _LOADED:
            _LOADED[key] = (image_processor(self.model_name), self._from_pretrained())
        proc, model = _LOADED[key]
        n_full = getattr(model.config, "num_hidden_layers", None)
        if self.n_layers is not None and n_full is not None and self.n_layers < n_full:
            cut_key = ("image", self.model_name, str(self.device), self.n_layers)
            if cut_key not in _LOADED:
                _LOADED[cut_key] = self._from_pretrained(num_hidden_layers=self.n_layers)
            model = _LOADED[cut_key]
        return proc, model


def _threads() -> int:
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    return max(1, min(8, cores))


@torch.no_grad()
def image_states(
    items: list,
    model_name: str,
    device: torch.device,
    cls_layers: Sequence[int] = (),
    token_layer: int | None = None,
    batch_size: int = BATCH_SIZE,
) -> tuple[dict, tuple | None]:
    """One encoder pass over the distinct images: ({layer: (n, width) float32 CLS token}, (flat float16 token states
    (T, width), offsets (n+1,)) of token_layer, or None). The encoder runs only up to the deepest layer asked for, in
    float32. While the device runs a batch, the next one is prepared in threads: the batch is cut into shares, and each
    thread reads, decodes and puts through the image processor one share. The number of shares follows the device:
    doubled when the device had to wait for a batch, halved when the batch was ready in time (the threads' Python work
    slows the thread that drives the device). The processor works on each image alone, so the pixel values do not
    depend on the split."""
    import warnings
    from concurrent.futures import ThreadPoolExecutor

    cls_layers = tuple(sorted(set(int(la) for la in cls_layers)))
    deepest = max(cls_layers + ((token_layer,) if token_layer is not None else ()))
    proc, model = FrozenImageEncoder(model_name, device, n_layers=deepest).load()
    assert all(1 <= la <= model.config.num_hidden_layers for la in cls_layers), (cls_layers, deepest)
    width = int(model.config.hidden_size)
    n_reg = int(getattr(model.config, "num_register_tokens", 0) or 0)
    n = len(items)
    cls = {la: np.zeros((n, width), dtype=np.float32) for la in cls_layers}
    flat, per_image = None, None
    batches = [list(range(s, min(n, s + batch_size))) for s in range(0, n, batch_size)]
    dev = torch.device(device)

    threads = _threads()

    def pixels(rows):
        return proc([load_image(items[r]) for r in rows])

    def prepare(rows, pool, shares):
        share = -(-len(rows) // shares)
        return torch.cat(list(pool.map(pixels, [rows[s : s + share] for s in range(0, len(rows), share)])))

    dtype = next(model.parameters()).dtype
    # the processor's warnings: filtered here, once for the threads (catch_warnings is not safe inside threads)
    with warnings.catch_warnings(), ThreadPoolExecutor(threads) as pool, ThreadPoolExecutor(1) as ahead:
        warnings.simplefilter("ignore")
        shares = threads
        nxt = ahead.submit(prepare, batches[0], pool, shares) if batches else None
        for b, rows in enumerate(batches):
            shares = max(1, shares // 2) if nxt.done() else min(threads, 2 * shares)
            pv = nxt.result()
            if b + 1 < len(batches):  # read the next batch while the device runs this one
                nxt = ahead.submit(prepare, batches[b + 1], pool, shares)
            hs = model(pixel_values=pv.to(dev, dtype=dtype), output_hidden_states=True).hidden_states
            s, e = rows[0], rows[-1] + 1
            for la in cls_layers:
                cls[la][s:e] = hs[la][:, 0].float().cpu().numpy()
            if token_layer is not None:
                h = hs[token_layer]
                tok = torch.cat([h[:, :1], h[:, 1 + n_reg :]], dim=1).half().cpu().numpy()  # CLS + patch tokens
                if flat is None:
                    per_image = tok.shape[1]
                    flat = np.zeros((n * per_image, width), dtype=np.float16)
                if tok.shape[1] != per_image:
                    raise ValueError(f"images of one column gave {tok.shape[1]} and {per_image} tokens")
                flat[s * per_image : e * per_image] = tok.reshape(-1, width)
    tokens = None
    if token_layer is not None:
        per_image = per_image or 0
        flat = flat if flat is not None else np.zeros((0, width), dtype=np.float16)
        tokens = (flat, (np.arange(n + 1) * per_image).astype(np.int64))
    return cls, tokens
