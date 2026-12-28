"""Independent primal and generic-adjoint checks for packed RHF Lambda."""

from __future__ import annotations

import numpy as np
import pytest
from generative_compiler.tensor import execute
from generative_compiler.tensor.runtime_aot import prepare_runtime_program
from generativeqc_compiler.cc.df_equations import (
    build_df_virtual_tiled_response_programs,
)
from generativeqc_compiler.cc.df_lambda import _paired_virtual_pullback


@pytest.mark.parametrize("shape", [(2, 3, 1), (3, 7, 2)])
def test_paired_virtual_pullback(shape: tuple[int, int, int]) -> None:
    """Test the full two-output pullback, signed zeros, non-finite inputs, and asymmetric seeds."""
    bundle = build_df_virtual_tiled_response_programs(*shape)
    base = prepare_runtime_program(
        bundle.amplitude_vjp.program, backend="cuda", preserve_reduction_order=False
    )
    pair = _paired_virtual_pullback(base)
    assert len(pair.live_nodes) < len(base.live_nodes)
    assert pair.provenance["pair_symmetric_doubles_seed"] == [1, 0, 3, 2]
    assert pair.provenance["paired_terms"] >= 1

    rng = np.random.default_rng(19204)
    feeds = {
        n.attrs["name"]: rng.normal(scale=0.2, size=n.spec.shape)
        for n in base.live_nodes
        if n.op == "input"
    }
    swap = (1, 0, 3, 2)
    for name, axes in (
        ("t2", swap),
        ("bvv", (0, 2, 1)),
        ("bar_df_virtual_doubles", swap),
    ):
        feeds[name] = feeds[name] + feeds[name].transpose(axes)
    original = execute(base, feeds).outputs
    paired = execute(pair, feeds).outputs
    assert set(original) == set(paired) == {"bar_t1", "bar_t2"}
    for key, expected in original.items():
        # NumPy's strided transpose views can change internal einsum loop order
        # by <= 4 ULPs across equivalent (1, 0, 3, 2) views; CUDA AOT materializes
        # contiguous row-major arena tiles before cuBLAS DGEMM.
        np.testing.assert_allclose(paired[key], expected, atol=1e-14, rtol=1e-14)

    # Signed-zero preservation on symmetric zero seeds.
    zero_feeds = {
        name: np.full_like(arr, -0.0) if name == "bar_df_virtual_doubles" else arr
        for name, arr in feeds.items()
    }
    zero_orig = execute(base, zero_feeds).outputs
    zero_pair = execute(pair, zero_feeds).outputs
    for key, expected in zero_orig.items():
        np.testing.assert_allclose(zero_pair[key], expected, atol=1e-15, rtol=1e-15)

    # Non-finite input rejection (NaN in symmetric doubles seed must be rejected).
    nan_feeds = {name: arr.copy() for name, arr in feeds.items()}
    nan_feeds["bar_df_virtual_doubles"][0, 1, 0, 1] = np.nan
    nan_feeds["bar_df_virtual_doubles"][1, 0, 1, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        execute(pair, nan_feeds)

    # Differentiate the original unprepared primal along a valid direction
    # for each input separately. The primal never uses the adjoint rewrite.
    for name in ("t1", "t2"):
        direction = rng.normal(size=feeds[name].shape)
        if name == "t2":
            direction = direction + direction.transpose(swap)
        h = 1e-3
        sample = {}
        for step in (-2, -1, 1, 2):
            displaced = {**feeds, name: feeds[name] + (step * h) * direction}
            result = execute(bundle.primal, displaced).outputs
            sample[step] = sum(
                np.vdot(y, feeds["bar_" + key]) for key, y in result.items()
            )
        reference = (sample[-2] - sample[2] + 8 * (sample[1] - sample[-1])) / (12 * h)
        actual = np.vdot(paired["bar_" + name], direction)
        np.testing.assert_allclose(actual, reference, atol=1e-9, rtol=1e-10)

    feeds["bar_df_virtual_doubles"][0, 1, 0, 1] += 0.5
    regular = execute(base, feeds).outputs
    invalid = execute(pair, feeds).outputs
    assert any(np.max(np.abs(regular[k] - invalid[k])) > 1e-8 for k in regular)
