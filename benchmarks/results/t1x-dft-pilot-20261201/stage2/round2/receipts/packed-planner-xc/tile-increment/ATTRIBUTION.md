# XC tile attribution on N′ + F4

Both arms use N′ and F4. The candidate also uses the 8,192-point SCF tile
and the matched force tile wherever the fully fitted XC owner qualifies.
This comparison provides attribution. The pre-declared whole-arm comparison
supplies the decision.

| Level | Route | N | Base mean s | Candidate mean s | Mean paired saving ms | Mean paired spread ms | Resolved | Pairs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L3 | Fitted | 8 | 0.978816401 | 0.961194412 | 19.162688 | 73.543277 | 2 | 48 |
| L3 | Exact | 13 | 2.365128320 | 2.360543914 | 5.152142 | 131.240791 | 1 | 87 |
| L5 | Fitted | 8 | 1.433329705 | 1.410759441 | 19.838761 | 103.048210 | 0 | 56 |
| L5 | Exact | 13 | 2.859463229 | 2.861626770 | -0.677982 | 112.368609 | 1 | 87 |

The L5 fitted mean saving was below the 30 ms design target. None of
the eight L5 fitted savings exceeded its own repeat spread. The exact
arms used the same tile configuration. The raw readback verified 278 cold
pairs and 598 commands. It checked the frozen caps, route, iteration and
physical Fock counts, settings, and alternation.
[Derived readback](analysis.json) · [Per-control medians](PAIRS.tsv) · [Window](window)
