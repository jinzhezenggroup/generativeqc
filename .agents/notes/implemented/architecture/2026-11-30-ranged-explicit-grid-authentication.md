# Decision: Authenticate explicit stationary grids during native range reads

Status: implemented
Date: 2026-11-30

Ranged KS snapshot setup already checks and hashes every point, weight and atom
owner. When the caller supplies a detached explicit grid, compare it on the
same bounded sweep instead of building a second explicit grid to compare and
then discard. The snapshot token, physical state and AO topology checks stay
independent. Value equality retains signed-zero equivalence; the native wire
digest still hashes the original bit patterns. The published stationary grid
and model identities use the retained caller grid identity, which includes its
provenance and bit patterns; neither replaces the native wire receipt.

Compatibility consumers can still materialize a grid when they need one. This
only removes the extra materialization transfer and storage for an already
supplied reference; neither the first digest read nor the topology sweep is
eliminated. The old non-ranged wire still validates its full arrays. A caller
that supplies an explicit grid selects the ranged path on CPU when supported;
CUDA and a CPU library without the range symbol keep their existing path.
With deferred CPU reads and no supplied grid, first materialization requires a
live snapshot token. A supplied or already materialized grid keeps its arrays
across replay; the replay still invalidates the derivative token.

`tests/python/test_snapshot_grid_wire.py` covers a live CPU snapshot replay and
point, weight, owner and size mismatch on short ranged chunks.
