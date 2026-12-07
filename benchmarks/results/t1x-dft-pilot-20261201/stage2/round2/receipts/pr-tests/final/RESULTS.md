# Final-tree CPU validation

The qz CPU run started at 04:16:00Z and finished at 04:24:20Z on
2026-12-07. It used the complete affected-area pytest selection in
[`qz-validate.sh`](../qz-validate.sh) on freshly built CPU libraries.
Pre-commit ran with the repository config on every path changed against
master `a0db0526f` in each tree. The checks used Python 3.13.12 and
pytest 9.2.0. Each suite skipped 48 cases that require a CUDA device.

| Tree | Revision | Hooks and build | Pytest |
| --- | --- | --- | --- |
| A, packed storage | `0207d7211` | [Hooks](A/hooks.txt), [build](A/build.txt) | [138 passed, 48 skipped](A/tests.txt) |
| C′, fitted XC on A | `112707e0f` | [Hooks](AC/hooks.txt), [build](AC/build.txt) | [151 passed, 48 skipped](AC/tests.txt) |
| B′, erf force panel on C′ | `3e8dc193c` | [Hooks](ACB/hooks.txt), [build](ACB/build.txt) | [152 passed, 48 skipped](ACB/tests.txt) |

All phases exited zero. The controller checked the pinned revisions and
clean tracked state before launching the suites. All three checkouts
also finished clean. [Controller](run-final-cpu.sh), [exit readback](add15-arm.exit)
