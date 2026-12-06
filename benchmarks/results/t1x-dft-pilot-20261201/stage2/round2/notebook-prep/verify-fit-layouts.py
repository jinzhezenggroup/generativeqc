"""Host-side checks for panel indexing and the occupied projection layouts."""

import importlib
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(sys.argv[1])))
probe = importlib.import_module("f2-campaign")


def triangular_panels():
    n, a, width = 19, 23, 27
    pairs = n * (n + 1) // 2
    packed = np.arange(pairs * a, dtype=np.float64).reshape(pairs, a)
    dense = np.full((n, n, a), np.nan)
    expected = np.empty_like(dense)
    for begin in range(0, pairs, width):
        for pair in range(begin, min(pairs, begin + width)):
            mu = int((math.sqrt(8 * pair + 1) - 1) / 2)
            if mu * (mu + 1) // 2 > pair:
                mu -= 1
            if (mu + 1) * (mu + 2) // 2 <= pair:
                mu += 1
            nu = pair - mu * (mu + 1) // 2
            dense[mu, nu] = dense[nu, mu] = packed[pair]
    for i in range(n):
        for j in range(n):
            mu, nu = max(i, j), min(i, j)
            expected[i, j] = packed[mu * (mu + 1) // 2 + nu]
    assert np.array_equal(dense, expected)
    assert pairs % width
    assert math.isqrt(8 * width + 1) ** 2 != 8 * width + 1
    return dense, {"n": n, "a": a, "pairs": pairs, "capacity": width, "tail": pairs % width}


def projection_case(rng, rank):
    n, a = 13, 23
    raw = rng.normal(size=(a, n, n))
    raw += raw.transpose(0, 2, 1)
    c = rng.normal(size=(n, rank))
    u = np.einsum("qmn,ni->miq", raw, c)
    u_by_mu = u.transpose(2, 1, 0).reshape((a * rank, n), order="F")
    projected = (u_by_mu @ c).reshape((a, rank, rank), order="F")
    oracle = c.T @ raw @ c
    np.testing.assert_allclose(projected, oracle, rtol=3e-13, atol=2e-12)
    tile = 7
    weights = []
    for start in range(0, a, tile):
        end = min(start + tile, a)
        left = c @ projected[start:end].transpose(1, 2, 0).reshape((rank, -1), order="F")
        weights.extend(left.reshape((n, rank, end - start), order="F").transpose(2, 0, 1) @ c.T)
    np.testing.assert_allclose(weights, c @ oracle @ c.T, rtol=3e-13, atol=2e-11)
    return {"rank": rank, "auxiliary": a, "width": tile, "tail": a % tile}


def main():
    dense, shape = triangular_panels()
    rng = np.random.default_rng(2801)
    delta = probe.matched_density_factors(dense, dense, np.eye(shape["n"]))
    assert all(delta[k] == 0 for k in ("factor_max_abs", "candidate_pair_asymmetry",
                                       "coulomb_delta_eh", "exchange_delta_eh"))
    with tempfile.TemporaryDirectory() as temp:
        roster = Path(temp) / "factor.full.bin"
        with roster.open("wb") as handle:
            np.array([shape["n"], shape["a"]], dtype="<u8").tofile(handle)
            dense.astype("<f8").tofile(handle)
        assert np.array_equal(probe.factor(roster), dense)
    print(json.dumps({"result": "PASS", "panel": shape, "matched_density_identity": delta,
                      "spectral_layout": [projection_case(rng, rank) for rank in (1, 4)]},
                     sort_keys=True))


if __name__ == "__main__":
    main()
