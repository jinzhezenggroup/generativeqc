# Decision: Admit dense CUDA ECP derivatives by actual storage and work

Status: implemented
Date: 2026-11-30

The CUDA diagnostic/controller inherited independent cutoffs on atoms, AOs,
primitives and ECP terms. Dense output is proportional to coordinates times
ordered AO pairs, while the checked grids run only for active ECP centers.
In particular, non-ECP spectator centers need storage but not an ECP grid pass.

Keep the existing host/device owner reservations, native signed-index guards,
primitive and grid work budgets, and the two-grid numerical acceptance gate.
Use the selected native library's ECP workspace query where available. Replace
the term-count cutoff with a guard on total term visits: the CUDA contraction
scans all terms for each triangular AO pair, active center and radial node of
both grids. These visits and angular pair-samples are separate upper bounds
under the existing ECP work allowance. The dense CPU provider is unchanged.

The existing lightweight tile-admission regression uses a nine-center,
129-term metadata shape and runs no new GPU work in default CI.
