# Direct erf review follow-through

[#3577](https://github.com/jinzhezenggroup/generativeqc/pull/3577) keeps geometry-only erf recomputation on ordinary Direct. The stack build remains based on merged #3575 and excludes #3577.

Review found two live owner-lifecycle issues. An energy-only preparation could leave optional topology charged when a later force handoff needed the space. A runtime Rys opt-out could also be ignored by an already prepared lease. `68db693b4` reclaims the topology after the force-memory stream drain, invalidates any graph borrower, decrements the charged bytes and refreshes free memory. The lease dispatch now checks the opt-out before choosing its topology. The handoff remains advisory and preserves the token and final stationary state. `7b1e6f337` reports the bytes reclaimed from this specific owner and checks them in the CUDA regression.

The CUDA ownership inventory validated all 472 files. The branch's changes in the native ownership ledger are +42/−27 scientific and +16/−3 runtime CUDA lines. The PR description keeps its Scope section and states the reason for retaining the canonical fallback.

The qz host fixtures passed 324 checks. The first actual C++ pass used a partial checkout and reported missing upstream libxc source trees. The full pinned upstream inputs and root build marker fixed those fixture dependencies. The additional warm opt-out and force-memory checks are CUDA-only. [qz host output](host-fixtures-qz.txt)

The first GitHub run after the review fix reported `ruff format` and `clang-format` changes. The hook bot's `a7da04bf6` was tree-identical to the local formatting fix, and the local checkout adopted the fast-forwarded branch before the next push. [Formatting run](https://github.com/jinzhezenggroup/generativeqc/actions/runs/47653900191/job/146095829858)

On `7b1e6f337`, core-c hit nine setup errors in `test_force_memory_density_lifetime`, each a `subprocess.CalledProcessError` from compiling its extracted `force.cpp` owner. `f4bb0fb21` wires the topology lease into that fixture, runs the production retire body and checks its release order under force pressure. The original density cases and the new geometry case pass in the qz fixture. [Failed CI job](https://github.com/jinzhezenggroup/generativeqc/actions/runs/47654352531/job/146098253298) · [qz host handoff receipt](force-handoff-qz.txt)

CI had no failures on `f4bb0fb21`. njzjz-bot approved it at 14:59:50Z and merged it at 15:24:58Z as `131b236d44875470093bf57a498af0f858dbfec0`. The subsequent fetch confirmed the merge on `origin/master`. [Merge receipt](merged-pr-3577.json)
