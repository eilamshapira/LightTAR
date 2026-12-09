"""Which encoder layers the parts read, as depths relative to the encoder, so they follow its number of layers."""

from __future__ import annotations

import math

import numpy as np

ATTENTION_DEPTH = 2 / 3  # the layer the attention reads by default: two thirds of the encoder's depth (8 of 12)
PLS_DEPTH = 0.5  # the adaptive PLS's second layer: the middle one (6 of 12); its first is the last (the embedding)


def n_layers(model_name: str) -> int:
    """The number of transformer layers of a checkpoint (text or image), read from its config without loading the
    model: hidden_states[n_layers] is its last hidden state."""
    from transformers import AutoConfig

    from ._encoder import cached_or_fetched

    return int(cached_or_fetched(AutoConfig.from_pretrained, model_name).num_hidden_layers)


def resolve_layer(spec, n: int) -> int:
    """A layer of an encoder with n transformer layers. An int is the layer's number (1 the first, n the last; a
    negative one counts from the last, -1 = n); a float in (0, 1] is a relative depth, the layer floor(spec * n + 0.5)
    (0.5: the middle layer, 6 of 12 or 12 of 24)."""
    if isinstance(spec, (bool, np.bool_)) or not isinstance(spec, (int, float, np.integer, np.floating)):
        raise TypeError(f"a layer is an int (its number) or a float in (0, 1] (a relative depth), not {spec!r}")
    if isinstance(spec, (int, np.integer)):
        layer = int(spec) + (n + 1 if spec < 0 else 0)
    elif 0.0 < spec <= 1.0:
        layer = math.floor(spec * n + 0.5)
    else:
        raise ValueError(f"a relative layer is a float in (0, 1], not {spec}")
    if not 1 <= layer <= n:
        raise ValueError(f"layer {spec!r} is out of range for an encoder with {n} layers")
    return layer
