"""Compatibility alias for ``generative_compiler.mlip.array_api_trace``."""

import importlib
import sys

sys.modules[__name__] = importlib.import_module(
    "generative_compiler.mlip.array_api_trace"
)
