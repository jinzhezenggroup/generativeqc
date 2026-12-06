"""Run the diagnostic endpoint with an optional detached common density."""

import os
from pathlib import Path
import runpy

from generativeqc import PrecisionCalculator
import numpy as np


if target := os.environ.get("S2R2_DF_FIXED_DENSITY"):
    singlepoint = PrecisionCalculator.singlepoint

    def save_density(self, *args, **kwargs):
        kwargs["properties"] = ("energy", "forces", "density")
        result = singlepoint(self, *args, **kwargs)
        np.save(target, result.density.matrix, allow_pickle=False)
        return result

    PrecisionCalculator.singlepoint = save_density

runpy.run_path(str(Path(__file__).with_name("profile_one.py")), run_name="__main__")
