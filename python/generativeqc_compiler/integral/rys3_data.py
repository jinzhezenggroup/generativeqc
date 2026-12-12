"""Three-root Rys interpolation data derived from GPU4PySCF.

Copyright 2021-2024 The PySCF Developers. All Rights Reserved.
Licensed under the Apache License, Version 2.0.  The numerical table is the
``nroots == 3`` slice of GPU4PySCF's ``gvhf-rys/rys_roots_dat.cu``.  GenerativeQC
keeps the attribution here because this file is emitted into generated CUDA.
"""

from ._rys_table_store import load_float_tuple as _load_float_tuple

RYS3_DEGREE = 13
RYS3_INTERVALS = 40

RYS3_SMALLX_R0 = (
    5.6939115967007355e-02,
    4.3719785275109391e-01,
    8.6949939491826234e-01,
)
RYS3_SMALLX_R1 = (
    -8.2610850830620065e-03,
    -3.7854752353988726e-02,
    -1.7456953408467386e-02,
)

RYS3_SMALLX_W0 = (
    4.6791393457269104e-01,
    3.6076157304813861e-01,
    1.7132449237917036e-01,
)

RYS3_SMALLX_W1 = (
    -5.6487691723447885e-02,
    -1.4907718645889767e-01,
    -1.2776845515098778e-01,
)

RYS3_LARGEX_R_DATA = (
    5.5253437422632601e00,
    1.7844927485432516e00,
    1.9016350919348812e-01,
)

RYS3_LARGEX_W_DATA = (
    5.1115688041124931e-03,
    1.7723149208382905e-01,
    8.1765693911205850e-01,
)

RYS3_RW_DATA = _load_float_tuple("rys3.rw_data")
