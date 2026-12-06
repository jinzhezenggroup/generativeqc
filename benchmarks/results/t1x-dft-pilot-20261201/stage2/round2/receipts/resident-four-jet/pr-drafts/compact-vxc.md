# Use indexed FP64 GEMM for compact fitted XC potential assembly

Reuse the existing prepared symmetric GEMM and scatter for the SCF XC
potential. It consumes the same active AO panels, weights and point
coefficients and publishes the same symmetric matrix. The point functional,
density projection, energy totals and stationary force have their incumbent
providers. The matrix reduction order changes within strict FP64.

## Scope

The diagnostic selects singleton restricted CUDA full-range and erf fitted
exchange owners, all-electron spherical orbital shells through d,
64–124 AOs and 4,096–8,192-point compact SCF tiles. The validated
off-block inputs also use auxiliaries through g and the packed DF owners.
The AO mapping, single-point launch capability, FP64 matrix hardware and
existing optional provider quote must all qualify. The provider and
output ownership stay inside 128 MiB.

Direct, exact radial corrections, nonlocal correlation, other precision
modes, batched point consumers and caller-owned capacity use the existing
provider selection. The generated potential remains available on allocation
or capability refusal. A production scope beyond the measured layouts
requires corresponding endpoint evidence.

## Validation

The H100 diagnostic published the indexed provider on every build of all
16 fitted control-level comparisons. All exact-correction controls kept
their existing route. No iteration, physical Fock count, tile or stationary
route changed. The largest switch-on/off difference was 2.274e-13 Eh and
8.257e-11 Eh/Bohr. The largest recorded provider-plus-matrix charge
was 100,782,368 bytes. The independent oracle checks and live device
headroom passed.

Separate cold E+F pairs on the fitted controls show a mean paired
saving of 100.823 ms on the smaller grid and 270.725 ms on the larger
grid. The savings exceeded repeat spread on seven and eight of the
eight controls, respectively. The pairs preserved convergence and
physical Fock counts and passed the same independent oracle caps.

## Refs

#3522, #3575

🤖 Generated with [Claude Code](https://claude.com/claude-code)
