"""Run the real build audit and record numbered automatic CUDA units opened."""
import json
import re
import runpy
import sys
from pathlib import Path

script, tree, report, *arguments = sys.argv[1:]
unit_dir = Path(tree).resolve() / "generated/libxc_semilocal_cuda"
opened = set()
original = Path.read_text


def observe(path, *args, **kwargs):
    if (path.parent.resolve() == unit_dir and
            re.fullmatch(r"generated_libxc_semilocal_cuda_\d+\.cu", path.name)):
        opened.add(path.name)
    return original(path, *args, **kwargs)


try:
    Path.read_text = observe
    sys.argv[:] = [script, *arguments]
    runpy.run_path(script, run_name="__main__")
finally:
    Path.read_text = original
    wrote = {"inspected_units": len(opened), "units": sorted(opened)}
    Path(report).write_text(json.dumps(wrote, indent=2) + "\n")
    print(json.dumps(wrote), flush=True)
