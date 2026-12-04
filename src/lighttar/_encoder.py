"""The frozen text encoder (e5-small-v2): cell strings, tokens, sentence embeddings, per-layer mean pools and the
token states of one layer. The encoder is never trained."""

from __future__ import annotations

import contextlib
import dataclasses
import itertools
import os

import numpy as np
import pandas as pd
import torch

MODEL_NAME = "intfloat/e5-small-v2"
MAX_LENGTH = 512
TOKEN_BUDGET = 32_768  # tokens per encoder batch for short texts (token states)
PREFIX_CHARS_PER_TOKEN = 8
PREFIX_MARGIN = 256
TOKENIZE_CHUNK = 500
MISSING_VALUE = "Unknown Value"  # the usual fill for a missing text cell

_LOADED: dict = {}
_IDS_CACHE: dict = {}
_IDS_CACHE_MAX = 100_000


def cell_texts(x: pd.DataFrame, col: str) -> list[str]:
    return x[col].astype(str).fillna("").tolist()


def passage(col: str, text: str) -> str:
    return f"passage: {col}: {text}"


def unique_texts(texts: list[str]) -> tuple[list[str], np.ndarray]:
    """(sorted distinct strings, each row's position among them)."""
    uniq, inverse = np.unique(np.array(texts, dtype=object), return_inverse=True)
    return uniq.tolist(), inverse.astype(np.int64)


def default_device(device=None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cached_or_fetched(from_pretrained, name: str, **kw):
    """from_pretrained(name) from the local Hugging Face cache when the files are there (no request to the Hub: the
    same files, and no network round trips on every load), else fetched from the Hub."""
    try:
        return from_pretrained(name, local_files_only=True, **kw)
    except OSError:
        return from_pretrained(name, **kw)


class FrozenEncoder:
    """The checkpoint in eval mode, read once per process and device. n_layers: a model with only the first n_layers
    transformer layers, loaded as its own model from the same checkpoint (the same weights; its hidden states are the
    full model's, bit for bit). A shallow-copied view of the full model that shares its layer modules is NOT used: with
    transformers 5 the hidden states are recorded through hooks on those shared modules and came out wrong, depending on
    the calls before."""

    def __init__(self, model_name: str, device: torch.device, n_layers: int | None = None):
        self.model_name, self.device, self.n_layers = model_name, device, n_layers

    def _from_pretrained(self, **kw):
        from transformers import AutoModel
        from transformers.utils import logging as hf_logging

        level = hf_logging.get_verbosity()
        hf_logging.set_verbosity_error()  # a cut model ignores the upper layers' weights: expected, not worth a warning
        try:
            model = cached_or_fetched(AutoModel.from_pretrained, self.model_name, **kw)
        finally:
            hf_logging.set_verbosity(level)
        model = model.to(self.device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return model

    def load(self):
        key = (self.model_name, str(self.device))
        if key not in _LOADED:
            from transformers import AutoTokenizer

            _LOADED[key] = (cached_or_fetched(AutoTokenizer.from_pretrained, self.model_name), self._from_pretrained())
        tok, model = _LOADED[key]
        n_full = getattr(model.config, "num_hidden_layers", None)
        if self.n_layers is not None and n_full is not None and self.n_layers < n_full:
            cut_key = (self.model_name, str(self.device), self.n_layers)
            if cut_key not in _LOADED:
                _LOADED[cut_key] = self._from_pretrained(num_hidden_layers=self.n_layers)
            model = _LOADED[cut_key]
        return tok, model


# ---------------------------------------------------------------------------------------- tokens


def _tokenize_threads() -> int:
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    return min(8, cores)


def _truncated_ids_chunk(tokenizer, strings: list[str], max_length: int) -> list[list[int]]:
    """tokenizer(..., truncation=True)["input_ids"]; a very long string is tokenized from a prefix when the prefix's
    ids are provably the full string's (the prefix filled max_length and its last kept token ends well before the
    cut)."""
    cut = PREFIX_CHARS_PER_TOKEN * max_length
    long_ = [i for i, s in enumerate(strings) if len(s) > cut]
    if not long_ or not getattr(tokenizer, "is_fast", False):
        return tokenizer(strings, truncation=True, max_length=max_length, padding=False)["input_ids"]
    out: list = [None] * len(strings)
    short = sorted(set(range(len(strings))) - set(long_))
    if short:
        for i, x in zip(
            short,
            tokenizer([strings[i] for i in short], truncation=True, max_length=max_length, padding=False)["input_ids"],
        ):
            out[i] = x
    pre = tokenizer(
        [strings[i][:cut] for i in long_],
        truncation=True,
        max_length=max_length,
        padding=False,
        return_offsets_mapping=True,
    )
    redo = []
    for i, x, off in zip(long_, pre["input_ids"], pre["offset_mapping"]):
        if len(x) < max_length or max(e for _, e in off) > cut - PREFIX_MARGIN:
            redo.append(i)
        else:
            out[i] = x
    if redo:
        for i, x in zip(
            redo,
            tokenizer([strings[i] for i in redo], truncation=True, max_length=max_length, padding=False)["input_ids"],
        ):
            out[i] = x
    return [list(x) for x in out]


def _truncated_ids_threaded(tokenizer, strings: list[str], max_length: int) -> list[list[int]]:
    n = _tokenize_threads()
    if n <= 1 or len(strings) <= TOKENIZE_CHUNK or not getattr(tokenizer, "is_fast", False):
        return _truncated_ids_chunk(tokenizer, strings, max_length)
    from concurrent.futures import ThreadPoolExecutor

    _truncated_ids_chunk(tokenizer, strings[:1], max_length)
    parts = [strings[i : i + TOKENIZE_CHUNK] for i in range(0, len(strings), TOKENIZE_CHUNK)]
    with ThreadPoolExecutor(n) as pool:
        return list(
            itertools.chain.from_iterable(pool.map(lambda p: _truncated_ids_chunk(tokenizer, p, max_length), parts))
        )


def truncated_ids(tokenizer, strings: list[str], max_length: int) -> list[np.ndarray]:
    """Token ids per string (int32 arrays, truncated, unpadded); each distinct string is tokenized once per process."""
    store = _IDS_CACHE.setdefault((getattr(tokenizer, "name_or_path", None), max_length), {})
    todo = [s for s in dict.fromkeys(strings) if s not in store]
    if todo:
        if sum(len(v) for v in _IDS_CACHE.values()) + len(todo) > _IDS_CACHE_MAX:
            _IDS_CACHE.clear()
            store = _IDS_CACHE.setdefault((getattr(tokenizer, "name_or_path", None), max_length), {})
            todo = list(dict.fromkeys(strings))
        for s, ids in zip(todo, _truncated_ids_threaded(tokenizer, todo, max_length)):
            store[s] = np.asarray(ids, dtype=np.int32)
    return [store[s] for s in strings]


class TokenStore:
    """The token ids of a list of strings in one flat array, and padded batches of any of its rows."""

    def __init__(self, strings: list[str], tokenizer, max_length: int):
        ids = truncated_ids(tokenizer, strings, max_length)
        self.lengths = np.array([len(i) for i in ids], dtype=np.int64)
        self.starts = np.concatenate([[0], np.cumsum(self.lengths)[:-1]]).astype(np.int64)
        self.flat = np.concatenate(ids).astype(np.int64) if ids else np.zeros(0, dtype=np.int64)
        self.pad_id = tokenizer.pad_token_id

    def batch(self, rows: np.ndarray, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """(input ids, attention mask) of the given rows, padded to the longest of them."""
        n = self.lengths[rows]
        pos = np.arange(int(n.max()))
        mask = pos[None, :] < n[:, None]
        input_ids = np.full(mask.shape, self.pad_id, dtype=np.int64)
        input_ids[mask] = self.flat[(self.starts[rows][:, None] + pos[None, :])[mask]]
        return torch.from_numpy(input_ids).to(device), torch.from_numpy(mask.astype(np.int64)).to(device)


def batch_plan(order: np.ndarray, lengths: np.ndarray, batch_size: int) -> list:
    """Rows per encoder batch in length order: at least batch_size rows, up to TOKEN_BUDGET // longest row."""
    out, i, n = [], 0, len(order)
    while i < n:
        j = min(n, i + batch_size)
        while j < n and j - i < 64 * batch_size and (j + 1 - i) * max(1, int(lengths[order[j]])) <= TOKEN_BUDGET:
            j += 1
        out.append(order[i:j])
        i = j
    return out


def _autocast(device: torch.device):
    """float16 on a GPU; elsewhere no autocast (not even a disabled one: older torch rejects float16 on the CPU)."""
    if device.type != "cuda":
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.float16)


# ---------------------------------------------------------------------------------------- encoder passes


@dataclasses.dataclass
class Encoded:
    """What one encoder pass over a list of strings keeps. tokens: the token states of one layer, (flat float16
    (T, width), offsets (n + 1,)) of each string's first max_tokens tokens, or None; pooled: {layer: (n, width) float32
    masked mean pool over every real token}."""

    tokens: tuple | None
    pooled: dict


def last_layer(model_name: str, device: torch.device) -> int:
    """The encoder's number of layers: hidden_states[last_layer] is its last hidden state."""
    return FrozenEncoder(model_name, device).load()[1].config.num_hidden_layers


def l2_normalised(e: np.ndarray) -> np.ndarray:
    return e / np.clip(np.linalg.norm(e, axis=1, keepdims=True), 1e-12, None)


@torch.no_grad()
def encode(
    strings: list[str],
    model_name: str,
    device: torch.device,
    token_layer: int | None = None,
    max_tokens: int = 0,
    pool_layers: tuple = (),
    batch_size: int = 64,
) -> Encoded:
    """One pass of the encoder over the strings, up to the deepest layer asked for: the token states of token_layer
    and the pools of pool_layers. The strings run in length order (batch_plan), in float16 on a GPU; the batches
    depend only on the strings, so a string's outputs do not depend on what else the pass keeps."""
    depth = max([token_layer or 0, *pool_layers])
    if depth < 1:
        raise ValueError("encode: nothing to keep")
    tok, model = FrozenEncoder(model_name, device, n_layers=depth).load()
    width = model.config.hidden_size
    store = TokenStore(strings, tok, MAX_LENGTH)
    pooled = {la: np.zeros((len(strings), width), dtype=np.float32) for la in pool_layers}
    if token_layer is not None:
        keep = np.minimum(store.lengths, max_tokens)
        offsets = np.concatenate([[0], np.cumsum(keep)]).astype(np.int64)
        flat = np.zeros((int(offsets[-1]), width), dtype=np.float16)
    for rows in batch_plan(np.argsort(store.lengths, kind="stable"), store.lengths, batch_size):
        ids, mask = store.batch(rows, device)
        with _autocast(device):
            hs = model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
        for la in pool_layers:
            hl = hs[la].float()
            m = mask.unsqueeze(-1).to(hl.dtype)
            pooled[la][rows] = ((hl * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)).cpu().numpy()
        if token_layer is not None:
            k = keep[rows]
            h = hs[token_layer][:, : int(k.max())]
            sel = torch.arange(h.shape[1], device=h.device)[None, :] < torch.as_tensor(k, device=h.device)[:, None]
            vals = h[sel].half().cpu().numpy()
            starts = offsets[rows]
            flat[np.repeat(starts - np.concatenate([[0], np.cumsum(k)[:-1]]), k) + np.arange(int(k.sum()))] = vals
    return Encoded((flat, offsets) if token_layer is not None else None, pooled)


def sentence_embeddings(strings: list[str], model_name: str, device: torch.device) -> np.ndarray:
    """(n, width) L2-normalised masked mean pool of the last layer, float32: the frozen sentence embedding. The same
    pass as the parts' (encode), so a string gets the same embedding whether it comes from here or from a pass that
    also keeps token states."""
    last = last_layer(model_name, device)
    return l2_normalised(encode(strings, model_name, device, pool_layers=(last,)).pooled[last])
