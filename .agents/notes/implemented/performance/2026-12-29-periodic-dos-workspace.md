# Bounded periodic spectral broadening

Implemented on 2026-12-29 for #4037 and #4038.

## Decision

Reduce the spectrum in blocks of at most 65,536 state/grid pairs. Limit
each grid slice to 4,096 points so both long grids and large collections
of states are bounded. Each FP64 offset, kernel or CDF block takes at
most 512 KiB. Several such blocks can coexist. Atom projections additionally
need an atom-by-grid-slice product. The returned grid, PDOS, state weights,
bands and sampled frequencies still scale with their natural dimensions.

A chunk over k points alone still leaves a full band-by-grid product.
Electronic and phonon DOS now use the same reduction. Only the electronic
path evaluates the analytic CDF. Its lower Lorentzian tail uses
`atan2(sigma, -offset) / pi` to avoid cancellation. Keep Gaussian erfc in
the standard library and stream its outputs directly into numeric storage.

For phonons, compute eigenvalues of the Hermitian dynamical matrix at
each q point. Discarding eigenvectors after constructing an entire
dispersion retained quadratic storage per q point. The dispersion API
itself still returns eigenvectors. Keep signed frequencies for the DOS
and the existing cutoff for zero-point energy and thermodynamics.

## Evidence

Each row compares the previous and new complete DOS calls in separate
Linux CPU processes with one BLAS thread, the same native library, and
four calls per process. The numbers are process high-water RSS in MiB
and median wall time in ms. SCF and force constants were prepared before
timing. The shared CPU load varied, so times are illustrative.

| Spectrum | Previous peak | New peak | Previous ms | New ms |
| --- | ---: | ---: | ---: | ---: |
| Electronic Gaussian | 231.9 | 65.4 | 316.3 | 146.6 |
| Electronic Lorentzian | 110.2 | 65.5 | 20.3 | 13.1 |
| Phonon Gaussian | 131.5 | 62.3 | 287.8 | 254.1 |
| Phonon Lorentzian | 154.0 | 62.1 | 213.1 | 213.1 |

- Electronic calculations used the triclinic H₂ from
  `test_periodic_bands_dos.py`, PBE-RKS/STO-3G, a 4×4×4 Gamma-centered
  mesh, two bands, and 12,501 points from −2 to 2 Ha with 0.02 Ha
  broadening. Each call reduced 1,600,128 state/grid pairs into total,
  integrated and two projected curves.
- Phonon calculations used the diamond cell from
  `test_periodic_phonons.py`, GFN2-xTB, 2×2×2 supercell force constants,
  an 8×8×8 mesh and 1,001 points from −300 to 3,000 cm⁻¹ with a width of
  25 cm⁻¹. Each call built 512 dynamical matrices and reduced 3,075,072
  mode/grid pairs. The returned zero-point energy was unchanged.

The CPU tests compare against direct sums with uneven k weights and
against a full phonon dispersion. They also check the analytic lower tail,
spin-resolved normalization and thermodynamic limits. Near acoustic zero
modes the square root amplifies solver roundoff. Use an absolute tolerance
on the broadened spectrum there.

## Revisit when

Reassess block sizes if the matrix products dominate profiles for large
projected outputs. Broadening still visits every state/grid pair. Any
scheme that cuts off tails needs an independent error bound for cumulative
and projected counts.
