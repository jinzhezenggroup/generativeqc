"""Generated DF Rys two-root coefficients; nodes are t² on [0,1].

Reproduce with tools/generate_df_rys2_table.py (mpmath, 90 decimal digits).
Four series per interval: ascending nodes, then corresponding weights.
The degree-17 Chebyshev interpolants cover [0,48] in two-unit intervals.
"""

from ._rys_table_store import load_float_matrix as _load_float_matrix

DF_RYS2_COEFFICIENTS = _load_float_matrix("df_rys2.coefficients")
