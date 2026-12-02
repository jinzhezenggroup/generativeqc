# Decision: Generate shared ordered AO jet products

Status: implemented
Date: 2026-12-02

## Problem

Master #3393 demonstrated that the CPU AO grid benefits from sharing the
left-to-right radial/axis product prefixes for the value and gradient. The
runtime hand-coded those slots, while its second- and third-order paths
multiplied all three factors independently for each slot.

## Decision

Build the CCA jet slots through order three as binary products in the existing
scalar expression graph. Intern the ordered operand pairs and let scalar CSE
retain only the shared prefixes. Lower the four bounded shapes to C++ with the
existing AO axis generator. The host runtime still owns packing, screening,
radial and axis factor lifetimes, term iteration, and output storage.

Do not flatten, sort, or factor the products algebraically: `(radial*x)*y` may
round, overflow, or underflow differently from `radial*(x*y)`. An individual
slot still multiplies in radial, x, y, z order, and its primitive and expansion
term accumulation order remains unchanged. The compiler does not add fused
operations or move the existing zero-radial skip. CUDA lowering is unchanged.

## Evidence

The generated scalar multiplication counts per contributing expansion term
(excluding radial/axis factor evaluation) are 3, 9, 19, and 34 for orders zero
through three. Master already used 3 and 9 for the first two shapes; the
previous indexed loops required 30 and 60 for the higher-order shapes. These
are arithmetic schedule counts, not latency estimates.

`tests/python/test_cpu_ao_jet_numerics.py` runs the actual host evaluator
against a separate long-double Leibniz implementation, including dense and
selected records, signed multi-primitive contractions, and the nonfinite and
underflow paths. A compiled test also compares every emitted accumulation
slot bit-for-bit against serial binary64 arithmetic with rounding-sensitive,
underflow-sensitive, overflow-sensitive, and signed-zero inputs.

The Release CPU DFT native suite passed. In a paired complete CPU energy and
analytic-force lifecycle on one pinned EPYC 7K62 core (GCC 11.4, OpenBLAS,
water/STO-3G, Direct FP64, grid 24 × 8 × 16), the baseline reused the same build
and replaced only its AO grid object with the one built from `1e7506b1a`.
Seven alternating pairs per method included preparation, cold/warm/moved
execution, and teardown:

| Method | Master median | Generated median | Paired median ratio | SCF iterations / Fock builds (cold, warm, moved) |
| --- | ---: | ---: | ---: | --- |
| PBE-RKS | 0.3468 s | 0.3416 s | 0.9846 | 10/12, 2/4, 9/11 |
| PBE0-RKS | 0.3377 s | 0.3325 s | 0.9849 | 9/11, 2/4, 9/11 |

All corresponding energies, nine force coordinates, SCF iterations, Fock
builds, and warm-start selections matched exactly. This is a host-specific
endpoint control, not a claim about all basis sets, grids, or CPU targets.
To repeat, compile `src/dft/ao_grid.cpp` and its generated header from the
baseline with the same CMake compile flags, substitute that object in the
shared-library link, and run:

```sh
PYTHONPATH=python:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  GENERATIVEQC_LIBRARY="$candidate" taskset -c "$core" python \
  benchmarks/native_cpu_ks_force_endpoint.py --spin rks --fitting none \
  --repeats 7 --baseline-library "$baseline" --output "$output"
```

## References

- Master #3393 (`4090330b9`) and its record,
  [scalar AO grid reuse](2026-12-01-scalar-ao-grid-reuse.md).
- `python tools/generate_ao_axis.py --check`
- `PYTHONPATH=python pytest -q tests/python/test_cpu_ao_jet_numerics.py`
