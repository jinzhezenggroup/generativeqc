"""2-root Rys interpolation data derived from GPU4PySCF.

Copyright 2021-2024 The PySCF Developers. All Rights Reserved.
Licensed under the Apache License, Version 2.0.  The numerical table is
the ``nroots == 2`` slice of GPU4PySCF's ``gvhf-rys/rys_roots_dat.cu``.
Source revision: ``db6bb7f12bf4b6465b7c5ff0a9741bc2be08318d``.
Source SHA-256: ``42d064e05fd7e8bf233ef295556b6ce10162053a74e778c0c39b6ac7213725d0``.
"""

from ._rys_table_store import load_float_tuple as _load_float_tuple

RYS2_DEGREE = 13
RYS2_INTERVALS = 40

RYS2_SMALLX_R0 = (
    1.15587109997047924e-01,
    7.41555747145809185e-01,
)
RYS2_SMALLX_R1 = (
    -2.27170511110173952e-02,
    -4.25890713379622060e-02,
)

RYS2_SMALLX_W0 = (
    6.52145154862546095e-01,
    3.47854845137453850e-01,
)

RYS2_SMALLX_W1 = (
    -1.22713621928597777e-01,
    -2.10619711404735566e-01,
)

RYS2_LARGEX_R_DATA = (
    2.72474487139158894e00,
    2.75255128608410948e-01,
)

RYS2_LARGEX_W_DATA = (
    9.17517095361369828e-02,
    9.08248290463863017e-01,
)

RYS2_RW_DATA = _load_float_tuple("rys2.rw_data")
