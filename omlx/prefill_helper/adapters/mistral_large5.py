# SPDX-License-Identifier: Apache-2.0
"""Mistral 5 NemoChonk (mistral_large5): split at any layer.

The three residual streams cross the cut ([B, L, streams, hidden]). A GDP layer
sends its conv window and recurrent state whole each chunk; a sparse attention
layer sends the K/V rows and indexer keys the chunk appended. A sparse layer
without an indexer reads the top-k of the last one before it, so that top-k
crosses too when the model has such layers. Masks come from each side's own
layers, since the model-level forward builds them from the first cache of
each kind and every cache stands at the same offset before a chunk.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from typing import Any

import mlx.core as mx
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.cache import ArraysCache, CacheList

from ...patches.mistral_large5.loading import load
from ...patches.mlx_lm_mtp import prompt_priming
from ..adapter import Arrays, Capture, HostArrays, StageAdapter, language_tensor


def _layers(lm: Any) -> list:
    return lm.model.layers


def _kv(item: Any) -> tuple[Any, Any]:
    """(key/value cache, indexer key cache or None) of a sparse layer."""
    if isinstance(item, CacheList):
        return item[0], item[1]
    return item, None


def _shares_top_k(lm: Any) -> bool:
    """Whether an attention layer reads the top-k of an indexer before it."""
    return any(
        not spec.is_linear_attention and not spec.has_indexer
        for spec in lm.args.layer_specs()
    )


def _run_layers(
    layers: list, cache: list, streams: mx.array, top_k: mx.array | None
) -> tuple[mx.array, mx.array | None]:
    probe = streams[..., 0, :]
    attention = next(
        (c for layer, c in zip(layers, cache) if not layer.is_linear_attention), None
    )
    linear = next(
        (c for layer, c in zip(layers, cache) if layer.is_linear_attention), None
    )
    fa_mask = (
        create_attention_mask(probe, _kv(attention)[0])
        if attention is not None
        else None
    )
    ssm_mask = create_ssm_mask(probe, linear) if linear is not None else None
    for layer, c in zip(layers, cache):
        streams, top_k = layer(
            streams,
            mask=ssm_mask if layer.is_linear_attention else fa_mask,
            cache=c,
            shared_topk_idx=top_k,
        )
    return streams, top_k


def _cache_state(i: int, item: Any, since: int | None) -> Arrays:
    """A layer's state after a chunk: sparse rows from ``since``, else every slot."""
    if isinstance(item, ArraysCache):
        return {f"{i}.{s}": v for s, v in enumerate(item.cache) if v is not None}
    start = since or 0
    kv, index = _kv(item)
    state = {
        f"{i}.k": kv.keys[..., start : kv.offset, :],
        f"{i}.v": kv.values[..., start : kv.offset, :],
    }
    if index is not None:
        state[f"{i}.ik"] = index.keys[..., start : index.offset, :]
    return state


class MistralLarge5Adapter(StageAdapter):
    model_types = ("mistral_large5",)
    contract = 1

    def layer_count(self, lm: Any) -> int:
        return len(_layers(lm))

    def resident(self, tensor: str) -> bool:
        # Vision and MTP never load on the helper.
        return language_tensor(tensor) and ".mtp." not in tensor

    def keep_first(self, lm: Any, k: int) -> None:
        lm.model.layers = _layers(lm)[:k]
        if "mtp" in lm:
            del lm["mtp"]

    @contextmanager
    def use_first(self, lm: Any, k: int):
        layers = _layers(lm)
        lm.model.layers = layers[:k]
        try:
            yield
        finally:
            lm.model.layers = layers

    def load_first(self, path: str, k: int, a8_min_tokens: int | None = None) -> Any:
        model, _ = load(path, lazy=True, load_mtp=False, load_vision=False)
        lm = model.language_model
        self.keep_first(lm, k)
        mx.eval(lm.parameters())
        return lm

    def run_first(
        self,
        lm: Any,
        cache: list,
        tokens: mx.array,
        next_tokens: int,
        inputs: HostArrays | None = None,
        capture: Capture | None = None,
    ) -> tuple[Arrays, Arrays]:
        before = {
            i: _kv(c)[0].offset for i, c in enumerate(cache) if not isinstance(c, ArraysCache)
        }
        h = lm.model.embed_tokens(tokens)
        streams = mx.broadcast_to(
            h[..., None, :], (*h.shape[:2], lm.model.num_residual_streams, h.shape[2])
        )
        streams, top_k = _run_layers(_layers(lm), cache, streams, None)
        state: Arrays = {}
        for i, c in enumerate(cache):
            state.update(_cache_state(i, c, before.get(i)))
        boundary = {"s": streams}
        if top_k is not None and _shares_top_k(lm):
            boundary["t"] = top_k
        mx.eval(list(boundary.values()), list(state.values()))
        return boundary, state

    def run_rest(
        self,
        prefill: Callable[..., Any],
        lm: Any,
        cache: list,
        tokens: mx.array,
        k: int,
        boundary: Arrays,
        state: Arrays,
        capture: Capture | None = None,
        **kwargs: Any,
    ) -> Any:
        streams, _ = _run_layers(
            _layers(lm)[k:], cache[k:], boundary["s"], boundary.get("t")
        )
        if not (
            lm._omlx_mtp_decode_enabled
            and "mtp" in lm
            and prompt_priming.capture_eligible(lm, cache)
        ):
            return None
        # Lightning MTP primes from the normed readout of every chunk.
        return lm.model.wide_residual_readout.read_normed(streams, lm.model.norm)

    def apply_state(self, cache: list, k: int, state: Arrays) -> None:
        for i in range(k):
            item = cache[i]
            if isinstance(item, ArraysCache):
                for slot in range(len(item.cache)):
                    value = state.get(f"{i}.{slot}")
                    if value is not None:
                        item[slot] = value
                continue
            keys = state[f"{i}.k"]
            if not keys.shape[2]:
                continue
            kv, index = _kv(item)
            kv.update_and_fetch(keys, state[f"{i}.v"])
            if index is not None:
                rows = state[f"{i}.ik"]
                index.update_and_fetch(rows, mx.zeros((*rows.shape[:3], 0), rows.dtype))

    def finish_chunk(self, lm: Any, tokens: mx.array, output: Any, cache: list) -> None:
        if output is not None:
            prompt_priming.maybe_capture(lm, tokens, output, cache)

    def prefix_state(self, cache: list, k: int) -> Arrays:
        state: Arrays = {}
        for i in range(k):
            state.update(_cache_state(i, cache[i], 0))
        mx.eval(list(state.values()))
        return state

    def load_prefix(self, cache: list, state: Arrays) -> None:
        self.apply_state(cache, len(cache), state)
