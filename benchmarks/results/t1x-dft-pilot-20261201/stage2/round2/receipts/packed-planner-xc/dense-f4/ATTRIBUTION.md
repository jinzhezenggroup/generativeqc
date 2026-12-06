# F4 with Automatic dense storage

The force trace confirmed dense storage for both fitted owners
in all 16 control-level comparisons. F4 enlarged the spectral erf tile
from 64 to 376 on two calls and from 64 to 512 on the other 14.
The checker recorded the tile selected within its capacity limit.
The library and E+F settings matched the declared comparison.

| Level | N | Automatic mean s | Automatic+F4 mean s | Mean paired saving ms | Mean paired spread ms | Resolved | Pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L3 | 8 | 1.213761772 | 1.189592055 | 27.212120 | 57.712735 | 3 | 44 |
| L5 | 8 | 1.670353062 | 1.635329544 | 38.356694 | 85.121778 | 2 | 48 |

The raw readback verified 92 pairs and 232 commands, including 32 untimed
engagement calls. The largest candidate differences from the fitted oracle
were 6.24541485e-9 Eh and 4.79702009e-6 Eh/Bohr. All compared endpoints
preserved convergence, route, iterations and physical Fock counts.
[Readback and engagement](analysis.json) · [Per-control medians](PAIRS.tsv) · [Window](window)
