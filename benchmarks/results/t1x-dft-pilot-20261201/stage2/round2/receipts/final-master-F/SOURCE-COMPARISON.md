# Final master F source comparison

Pinned F is `5f8269e5c630855e07bde02e06caedecb14d4ffb`. The fetch and readback are in `F-fetch.tsv`. The qualified A snapshot is `78472ee77614173123b50880c1c7c6722385a1de`. Its touched paths equal the squash tree `3b8432d65` exactly. The qualified C′ snapshot is `69798d3c041204aa57e4b3a1b9b49a287320cf2c` on `2d8e0b596`. C′ merged as `524e423b6`. B′ was closed in `8167c7a8c`, with its work subsumed by #3583.

The two full patches, diff stats and per-path first-parent attribution are under `comparison/`. The comparison uses the A paths changed relative to `a0db0526f` and the C′ increment relative to `2d8e0b596`.

| Qualified tree | Changed path on F | Attribution |
| --- | --- | --- |
| A | `src/dft/compact_range_df_policy.hpp` | #3582 adds the compact XC potential admission and the joint resident-AO memory quote. |
| A | `src/dft/cuda_ks.cpp` | #3587 adds low-FP64 combined exchange retention. #3584 adds resident AO and the low-FP64 grid policy. #3595 changes the compact XC execution and preservation of the occupied frame across an unsuccessful probe. #3582 adds the qualified compact XC specialization and its readback. #3599 changes strict restricted cold-start DIIS and its bookkeeping. |
| A | `src/methods/dft_method.cpp` | #3584 adds the low-FP64 tile policy. #3582 adds the full-rate compact DF XC automatic tile and its live force-headroom check. |
| A | `src/scf/cuda/df_plan_setup.cpp` | #3585 adds the low-FP64 split-K setup policy. #3596 adds bounded bra-overlap screening and exact zero-column whitening compaction. |
| A | `tests/python/test_ks_mixed_retry_handoff.py` | #3582 supplies the XC layout in the mixed-retry host probe. |
| C′ | `src/dft/cuda_ks.cpp` | Before the squash, #3595 changes the meta-GGA large-batch threshold and the fitted occupied-frame handling. After the squash, #3599 changes strict restricted DIIS. The other C′ touched paths match F. |

#3596 is visible in the A comparison through DF setup. Its changes to individual DF kernels lie outside C′'s touched paths. The source comparison leaves the device checks to the F qualification.

The final paper route-counter list from addendum 7a remains in force. The withdrawal of addendum 20 means the report needs no witness-restart counter.

PyPI's source distribution and CUDA-12 wheel both listed GPU4PySCF 1.9.3 at the time recorded in `releases/checked.utc`. The official GitHub latest release also listed v1.9.3. The registered site remains pinned to 1.9.3. The runtime version is checked in the development worker receipt. [PyPI source package](https://pypi.org/project/gpu4pyscf/) · [PyPI CUDA-12 wheel](https://pypi.org/project/gpu4pyscf-cuda12x/) · [Upstream GitHub release](https://github.com/pyscf/gpu4pyscf/releases/tag/v1.9.3)
