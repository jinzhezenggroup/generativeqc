# Decision: contract CUDA compatibility ECP derivatives on the producing device

Status: implemented
Date: 2026-12-01

The CUDA compatibility force path previously exported the checked ECP operator
derivatives as two dense host arrays, then uploaded them and D into a TensorIR
consumer. Borrow the exact accepted resident spin densities and system instead.
Use the original coarse/refined grid gate and contract each refined derivative
panel on the density owner's stream. The provider publishes local and nonlocal
positive energy gradients separately; the classical effective-charge and
electronic ECP terms remain independent. The final nine-source reduction stays
unchanged.

The dense operator panels are still device scratch, so the quote retains their
full capacity and adds the compact device output. There is no dense derivative
copy on the selected path. Host staging and copies are counted independently.
An unavailable quote may select the bounded legacy export; a failure after
selection never retries it. Short capacity, invalid density or stale snapshot
must leave caller storage untouched.
