# CPU checks before Addendum 9 qualification

The archived stack's native SCF result and stationary force trace give
4,096 / 1,024 points on every counted control at L3 and L5. The JSON
artifact also stores each control's own maximum force difference from
the Addendum 8 plain both+F4 pairs with the same settings. The corrected
F5 force rule uses these floors. [Tile and floor evidence](archive-evidence.json)

The original stack's two Direct off repetitions per control and level
gave unequal SCF-history bits in all four comparisons. Energy agreed
bit-for-bit in one comparison. Each Direct F5 result therefore needs a
comparison to the local repeat values. The run receipt pins the binary
and the raw archive. [Direct repeats](direct-repeat-floor.json)

The qz native host probe compiled and passed. It checks both AO bounds,
the lower and upper auxiliary bounds, the explicit 1,024 exclusion,
the orbital and auxiliary shell classes, no concurrent erf owner in
global hybrid and RI-JK RHF, nonlocal correlation, an explicit layout
or capacity contract, and a one-byte-under composite quote. The compact
XC probe checks the 8,192 / 4,096 / 2,048 / 1,024 descent and the
default-off result. CUDA engagement remains a separate check.
[Host receipt](host-policy-qz.txt)

The CPU image lacked `c++`. A private qz temporary toolchain used
Ubuntu's signed package metadata and an extracted GCC 11 sysroot.
An initial package download returned 404 for the outdated apt candidates
for binutils, libc headers and kernel headers. The base Jammy packages
resolved those paths. The build then needed the private sysroot and
linker aliases. The successful probe used `g++-11 --sysroot` and ran
on qz with the registered source headers.
[Host test source](../../prototype-packed-planner-xc/planner-policy-probe.cpp)

Python 3.13 reproduced each Addendum 8 model result when its old all-on
pairs were supplied to the new declaring reducer. Model data comes from
the registered review-1 fixtures. [Calibration fixture](projection-null-qz.txt)
