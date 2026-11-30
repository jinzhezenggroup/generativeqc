# Decision: admit explicit binary-scaled Becke products by exponent range

Status: implemented
Date: 2026-11-30

The first-gradient pair lowering used an atom count from initial qualification
as a representation limit, even when a larger ordinary phased arena is
already available. Replace it with signed exponent capacity, separately from
the qualified 96–128-atom automatic crossover. Larger native phased storage
is independently enabled by #3250, not allocated by this selector.

Each row has at most `atoms - 1` factors in `[0, 1]`. A positive IEEE binary64
factor is at least `2^-1074`; the absolute exponent starts at 1 and loses at
most 1074 per multiply, including mantissa renormalization. All absolute
exponents are stored exactly in doubles. The difference of any two row
exponents is bounded by the width of that same interval, including zero rows.
Reserve one further factor's range and a unit for exclusion/normalization
arithmetic. Both the generated and native guards use this bound and native
compilation compares the constants. A serial normalization fallback must
read and write the same representation as the product and reverse phases.

The explicit request still requires center geometry and already leased phase
storage and cannot coexist with normalized primitive adjoints, which borrow
the same field. No new buffers, grid points, or arithmetic reordering are
introduced. Do not expand the automatic crossover without source-matched
end-to-end E/F qualification. See the original
[decision](../performance/2026-10-12-becke-binary-scaled-products.md) for its
default-selection evidence.

The existing host geometry probe compares 129-atom scaled and logarithmic
responses with and without the center cache and through moved/replayed inputs.
A finite Slurm RTX 5090 run of the generated normalization at 128 and 129 atoms
and 33 points reproduced direct FP64 products and packed relative exponents
exactly; the largest bar error was `2.23e-16`. It exercises the serial kernel
and the cooperative entry's fallback above shared capacity. This is not a
complete E/F timing or a claim of automatic promotion.
