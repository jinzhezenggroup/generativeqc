"""Read the version and loaded locations in the registered reference environment."""

import json
import os
from pathlib import Path
import subprocess
import sys

config = json.loads(Path(sys.argv[1]).read_text())
probe = '''
import json
import sys
import cupy
import gpu4pyscf
import numpy
import pyscf
from gpu4pyscf.dft import libxc as gpu_libxc
from pyscf.dft import libxc as cpu_libxc

modules = (cupy, gpu4pyscf, numpy, pyscf)
versions = dict((mod.__name__, mod.__version__) for mod in modules)
versions['pyscf_libxc'] = cpu_libxc.libxc_version()
versions['gpu4pyscf_libxc'] = gpu_libxc.__version__
print(json.dumps(dict(versions=versions,
    modules={mod.__name__: mod.__file__ for mod in (*modules, gpu_libxc, cpu_libxc)},
    interpreter=sys.executable)))
'''
engine = 'gpu4pyscf'
environment = {**os.environ, **config['environment'], **config['arm_environment'][engine]}
lines = subprocess.check_output([config['interpreters'][engine], '-B', '-c', probe],
                                cwd=config['source'], env=environment, text=True, timeout=90).splitlines()
receipt = json.loads(lines[-1])
receipt['label'] = 'rehearsal on pre-merge tree R; non-deciding'
receipt['reference_site'] = config['gpu4pyscf_override']['site']
if receipt['versions']['gpu4pyscf'] != '1.9.3':
    raise ValueError(f'wrong registered GPU4PySCF version: {receipt["versions"]}')
print(json.dumps(receipt, indent=2, sort_keys=True))
