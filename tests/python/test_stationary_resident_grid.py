"""Regression guards for stationary CUDA reuse of the native resident grid."""

import numpy as np
from generativeqc._stationary_cuda_sources import _CudaSources


def test_profile_owner_mapping_supports_ragged_and_legacy_tiles() -> None:
    """A tile may cross unequal atom extents; the final prefix is exclusive."""
    source = object.__new__(_CudaSources)
    source._grid_offsets = np.array([0, 2, 7, 10], dtype=np.uint64)
    np.testing.assert_array_equal(
        source._molecular_owners(1, 7, 0), [0, 1, 1, 1, 1, 1, 2]
    )
    np.testing.assert_array_equal(
        source._molecular_owners(1, 7, 3), [0, 0, 1, 1, 1, 2, 2]
    )
