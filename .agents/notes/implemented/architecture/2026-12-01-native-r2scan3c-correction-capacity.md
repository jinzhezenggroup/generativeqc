# Decision: Share the native r2SCAN-3c correction fleet capacity

Status: implemented
Date: 2026-12-01

The Python CUDA quote assembled separate D4 and gCP fleet capacities, while
native preparation skipped the 3c fleet check and subtracted gCP separately
for each solver. Both now use one allocation-free inventory of retained D4
and gCP owners. The equal-share minimum is the largest combined item charge
times the fleet size, not the sum of retained bytes. This reserves the gCP
gradient staging even for an energy-only batch. Directional storage remains
under the separate Hessian owner.

Keep the host/device fields separate: host staging and device tables overlap
the D4 solve, but do not imply a process RSS or total KS host lease. Native
preparation refuses an undersized fleet cap before preparing correction
owners. The Python capacity adapter presents the checked receipt without
reaggregating per-item plans. Ordinary standalone D4 is unchanged.

The CPU projection supplies only the correction capacity; a CPU 3c total
resource plan still needs the meta-GGA electronic capacity, basis/grid and
prepared lifetime qualification. Do not add a CLI-only admission shortcut.
