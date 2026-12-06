"""Superseding PS-1 entry point using paired changes in stream-cost units."""

import importlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
importlib.import_module("project-round2").main()
