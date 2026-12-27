"""Compatibility alias for ``generative_compiler.mlip.spec``."""

import importlib
import sys

sys.modules[__name__] = importlib.import_module("generative_compiler.mlip.spec")
