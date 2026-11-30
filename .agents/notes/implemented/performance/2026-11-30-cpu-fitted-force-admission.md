# Decision: Admit CPU compatibility forces by storage and work

Status: implemented
Date: 2026-11-30

The CPU compatibility force endpoint inherited the dense-provider geometry
and primitive limits and imposed a separate 64-AO limit for fitted integrals.
The all-electron fitted source instead publishes compact integral gradients
from a live prepared owner. It does not materialize an atom-by-AO-pair
integral derivative tensor. Rejecting a system by shape discarded valid
requests even when the additional host inventory fit.

Use checked arithmetic for the reported shape inventory. Keep the existing
256 MiB additional host budget before snapshot export; keep the work budgets
for exact LR quartets, grid pairs and nonlocal correlation before derivative
execution. Native fitted response resources remain owned separately. The
all-electron Direct compatibility route uses the same checked inventory and
its existing two-million-record guard (including full quartet passes), not a
16-AO/eight-atom/128-primitive proxy. The scalar-ECP provider additionally
reserves the larger checked-grid or analytic owner and bounds radial term
visits before export. Diagnostics without a complete host promise still
cap the dense ECP export and its provider. Angular/component checks, fitted
source identity and all numerical gates are unchanged. The change does not
promise that every memory-admitted system can complete within a practical runtime.

The existing CI cases now check host-budget refusal before snapshot export
and overflowing fitted AO extents without partial publication. Large endpoint
qualification is opt-in and does not change the default CI matrix.

On the 9-atom WB97M-V water trimer, independent PySCF 2.14.0 reconverged
finite differences agreed with the mixed STO-3G route to 6.37e-9 Eh/Bohr
across all 27 force components. Fully fitted def2-SVP (72 AOs) agreed to
9.45e-9 Eh/Bohr across nine sampled components. The former performed
2,170,476 exact LR primitive records and the latter performed none; both
completed the force endpoint and kept the original work bounds. A shape-only
75-AO, 9-atom, 144-primitive request quoted 76,988,344 bytes.

The local nine-atom, 12-AO Na/H PBE scalar-ECP compatibility endpoint
converged in seven SCF iterations. Its 93,210,624 ECP quadrature pair
samples and 6,144 conservatively counted radial term visits fit the
200-million-work bound. With 65,760,976 additional host bytes quoted, the
complete energy and force took 11.04 seconds on the local CPU; matched-grid
PySCF 2.14.0 agreed to 1.60e-13 Eh and 1.64e-12 Eh/Bohr over all 27 forces.
