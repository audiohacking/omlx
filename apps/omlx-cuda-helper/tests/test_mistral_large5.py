# SPDX-License-Identifier: Apache-2.0
"""Mistral 5 NemoChonk stages must reproduce the oMLX contract fixture."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
mistral_large5 = pytest.importorskip("omlx_cuda_helper.families.mistral_large5")

from omlx_cuda_helper.families.mistral_large5.stage import load_stage  # noqa: E402

# Recorded by tests/fixtures/record_prefill_contract.py in the oMLX tree.
FIXTURE = Path(__file__).parents[3] / "tests/fixtures/prefill_contract/mistral_large5"
needs_fixture = pytest.mark.skipif(
    not FIXTURE.exists(), reason="the oMLX contract fixture is not next to this tree"
)


def _case():
    meta = json.loads((FIXTURE / "meta.json").read_text())
    data = np.load(FIXTURE / "case.npz")
    arrays = {name: (data[name], dtype) for name, dtype, _, _ in meta["manifest"]}
    return meta, arrays


def _group(arrays, tag):
    return {n[len(tag) :]: v for n, v in arrays.items() if n.startswith(tag)}


def _compare(tag, got, want, meta):
    assert sorted(got) == sorted(want), tag
    for name, (data, dtype) in got.items():
        expected, expected_dtype = want[name]
        assert (dtype, data.dtype, data.shape) == (
            expected_dtype,
            expected.dtype,
            expected.shape,
        ), tag + name
        if data.dtype.kind == "f":
            np.testing.assert_allclose(
                data, expected, rtol=meta["rtol"], atol=meta["atol"], err_msg=tag + name
            )
        else:
            # A top-k is a set of keys per row; its order is the backend's.
            np.testing.assert_array_equal(
                np.sort(data, axis=-1), np.sort(expected, axis=-1), err_msg=tag + name
            )


@needs_fixture
@pytest.mark.parametrize(
    "bounds", [(0, 3), (0, 1, 3), (0, 4)], ids=["one-stage", "two-stages", "more-held"]
)
def test_stages_reproduce_the_contract_fixture(bounds):
    meta, arrays = _case()
    k, sizes, skip = meta["layers"], meta["sizes"], meta["prefix_chunks"]
    assert meta["contract"] == mistral_large5.CONTRACT
    stages = [
        load_stage(FIXTURE / "model", first, last)
        for first, last in zip(bounds, bounds[1:])
    ]
    for stage in stages:
        # A layer loaded again after a long prompt runs as at the first load.
        stage.drop_layer()
        stage.add_layer()
        stage.enable_kernels()
    jobs = [s.new_job(min(s.last, k) - s.first) for s in stages]
    for stage, job in zip(stages, jobs):
        stage.load_prefix(job, _group(arrays, "p:"))

    tokens = np.asarray(meta["ids"], dtype=np.int32)[sum(sizes[:skip]) :]
    start = 0
    for index, size in enumerate(sizes[skip:]):
        boundary, state = None, {}
        for stage, job in zip(stages, jobs):
            boundary, own = stage.run(
                job,
                start=start,
                tokens=tokens[start : start + size],
                boundary=boundary,
                inputs={},
                following=0,
                capture=None,
            )
            state.update(own)
        start += size
        _compare(f"b{index}:", boundary, _group(arrays, f"b{index}:"), meta)
        _compare(f"s{index}:", state, _group(arrays, f"s{index}:"), meta)


@needs_fixture
def test_plan_counts_only_what_a_stage_loads():
    shared, layers = mistral_large5.plan(FIXTURE / "model")
    assert len(layers) == 6 and min(layers) > 0
    # The embedding is shared; the output head and the final norm stay on the host.
    assert shared == 64 * 64 * 4
    assert not mistral_large5.resident("language_model.lm_head.weight")
    assert not mistral_large5.resident("language_model.mtp.norm.weight")
