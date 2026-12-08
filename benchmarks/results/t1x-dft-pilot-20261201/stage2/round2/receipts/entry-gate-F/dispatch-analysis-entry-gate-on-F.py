"""Reduce one completed grid with the frozen entry gate on F analyzer."""

from importlib.util import module_from_spec, spec_from_file_location
import os
import sys

registered, *args = sys.argv[1:]
spec = spec_from_file_location('registered_gate', registered)
gate = module_from_spec(spec)
spec.loader.exec_module(gate)
block, level = os.environ.pop('GQC_ENTRY_GATE_F_SLICE').split('-l')
level = int(level)
if level not in gate.LEVELS:
    raise ValueError(f'unregistered grid level {level}')
gate.TREATMENTS = {block: gate.TREATMENTS[block]}
gate.LEVELS = (level,)
sys.argv = [registered, *args]
gate.main()
