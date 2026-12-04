"""Generated ECP pair contraction against a direct bilinear oracle (#3531).

Verifies that skipping the local-channel angular loop when `potential[0] == 0`
(Stuttgart Br/I MDF potentials) preserves exact bitwise parity with the direct
bilinear sum while keeping nonzero local channels exact for both values and
first nuclear derivatives.
"""

from __future__ import annotations

import ctypes
import shutil
import subprocess

import numpy as np
import pytest
from generativeqc_compiler.integral.ecp_projector import emit_ecp_quadrature_cpp

PROBE = r"""
#include "ecp.hpp"
#include <vector>
struct Jet { double v[4]; };
struct Point { double x, y, z, weight; double harmonics[16]; };
extern "C" int projector_count() { return generativeqc::generated::ecp_projector_count; }
extern "C" void contract(const double* potential, const double* weights, int nq,
                         const double* va, const double* vb, const double* pa,
                         const double* pb, int derivatives, double* out) {
  constexpr int np = generativeqc::generated::ecp_projector_count;
  std::vector<Point> sphere(nq);
  std::vector<Jet> a(nq), b(nq), ja(np), jb(np);
  for (int q = 0; q < nq; ++q) {
    sphere[q].weight = weights[q];
    for (int d = 0; d < 4; ++d) {
      a[q].v[d] = va[4 * q + d];
      b[q].v[d] = vb[4 * q + d];
    }
  }
  for (int m = 0; m < np; ++m)
    for (int d = 0; d < 4; ++d) {
      ja[m].v[d] = pa[4 * m + d];
      jb[m].v[d] = pb[4 * m + d];
    }
  double parts[2][10];
  generativeqc::generated::ecp_contract_potentials(potential, sphere.data(), nq, a.data(),
                                                   b.data(), ja.data(), jb.data(),
                                                   derivatives != 0, parts);
  for (int part = 0; part < 2; ++part)
    for (int k = 0; k < 10; ++k) out[10 * part + k] = parts[part][k];
}
"""

CHANNEL_SIZES = (1, 3, 5, 7)


@pytest.fixture(scope="module")
def contract(tmp_path_factory: pytest.TempPathFactory) -> ctypes.CDLL:
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("The compiled host quadrature needs a C++ compiler")
    folder = tmp_path_factory.mktemp("ecp_local_channel")
    (folder / "ecp.hpp").write_text(emit_ecp_quadrature_cpp())
    source = folder / "probe.cpp"
    source.write_text(PROBE)
    so = folder / "probe.so"
    subprocess.run(
        [compiler, "-std=c++20", "-O2", "-fPIC", "-shared", str(source), "-o", str(so)],
        check=True,
    )
    library = ctypes.CDLL(str(so))
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    library.contract.argtypes = [
        array,
        array,
        ctypes.c_int,
        array,
        array,
        array,
        array,
        ctypes.c_int,
        array,
    ]
    library.contract.restype = None
    library.projector_count.restype = ctypes.c_int
    return library


def _oracle(
    potential: np.ndarray,
    weights: np.ndarray,
    va: np.ndarray,
    vb: np.ndarray,
    pa: np.ndarray,
    pb: np.ndarray,
    derivatives: bool,
) -> np.ndarray:
    parts = np.zeros((2, 10))
    radial = np.repeat(potential[1:], CHANNEL_SIZES)
    for part, (x, y, w) in enumerate(
        ((va, vb, potential[0] * weights), (pa, pb, radial))
    ):
        parts[part, 0] = np.sum(w * x[:, 0] * y[:, 0])
        if derivatives:
            for d in range(1, 4):
                parts[part, d] = np.sum(w * y[:, 0] * x[:, d])
                parts[part, 3 + d] = np.sum(w * x[:, 0] * y[:, d])
                parts[part, 6 + d] = -(parts[part, d] + parts[part, 3 + d])
    return parts


@pytest.mark.parametrize("derivatives", (False, True))
@pytest.mark.parametrize("local", (0.0, -0.0, 0.37, -2.6e-3))
def test_ecp_zero_local_channel_guard_matches_oracle(
    contract: ctypes.CDLL, local: float, derivatives: bool
) -> None:
    assert contract.projector_count() == sum(CHANNEL_SIZES)
    rng = np.random.default_rng(20261204)
    nq = 2 * 12 * 12
    weights = rng.uniform(0.01, 1.0, nq)
    va, vb = rng.normal(size=(2, nq, 4))
    pa, pb = rng.normal(size=(2, sum(CHANNEL_SIZES), 4))
    potential = np.array([local, 1.7, -0.9, 0.45, -0.12])
    out = np.empty(20)
    contract.contract(potential, weights, nq, va, vb, pa, pb, int(derivatives), out)
    measured = out.reshape(2, 10)
    expected = _oracle(potential, weights, va, vb, pa, pb, derivatives)
    scale = (
        np.abs(weights).sum() * np.abs(va).max() * np.abs(vb).max() * abs(local) + 1.0
    )
    np.testing.assert_allclose(measured, expected, rtol=1e-13, atol=1e-14 * scale)
    if local == 0:
        assert np.all(measured[0] == 0)
    else:
        assert np.count_nonzero(measured[0]) == (10 if derivatives else 1)
    assert np.count_nonzero(measured[1]) == (10 if derivatives else 1)
