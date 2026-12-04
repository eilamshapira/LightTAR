"""The frozen image encoder (DINOv3 ViT-S/16 by default): image loading and one encoder pass per image column that
returns the CLS token of chosen layers and the token states of one layer. The encoder is never trained.

Images are loaded as RGB and shrunk to at most 512 pixels on their longest side, then passed through the checkpoint's
image processor. hidden_states[l][:, 0] is the CLS token after transformer layer l, before the final layer norm (layer
0 is the patch embedding). The token states of a layer are its CLS token followed by its patch tokens; the register
tokens are left out."""

from __future__ import annotations

import io
import os
from collections.abc import Sequence

import numpy as np
import torch

IMAGE_MODEL_NAME = "facebook/dinov3-vits16-pretrain-lvd1689m"
MAX_IMAGE_SIZE = 512  # longest side after loading (thumbnail, LANCZOS)
BATCH_SIZE = 64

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


def _need_image_extra():
    try:
        import PIL  # noqa: F401
        import torchvision  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "image columns need Pillow and torchvision (the image processor): pip install 'lighttar[image]'"
        ) from e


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

    def n_full(self) -> int:
        return int(self.load()[1].config.num_hidden_layers)

    def load(self):
        key = ("image", self.model_name, str(self.device))
        if key not in _LOADED:
            from transformers import AutoImageProcessor

            _need_image_extra()

            _LOADED[key] = (AutoImageProcessor.from_pretrained(self.model_name, use_fast=True), self._from_pretrained())
        proc, model = _LOADED[key]
        n_full = getattr(model.config, "num_hidden_layers", None)
        if self.n_layers is not None and n_full is not None and self.n_layers < n_full:
            cut_key = ("image", self.model_name, str(self.device), self.n_layers)
            if cut_key not in _LOADED:
                _LOADED[cut_key] = self._from_pretrained(num_hidden_layers=self.n_layers)
            model = _LOADED[cut_key]
        return proc, model


def last_layer(model_name: str, device: torch.device) -> int:
    """The encoder's number of transformer layers (the index of its last hidden state)."""
    return FrozenImageEncoder(model_name, device).n_full()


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
        return proc(images=[load_image(items[r]) for r in rows], return_tensors="pt")["pixel_values"]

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
