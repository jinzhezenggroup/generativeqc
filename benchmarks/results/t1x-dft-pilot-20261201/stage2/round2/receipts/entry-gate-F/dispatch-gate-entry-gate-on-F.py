"""Entry gate on F. Dispatch one registered grid on its assigned notebook."""

from contextlib import contextmanager
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

LABEL = 'entry gate on F'
SUFFIX = 'entry-gate-on-F'


def persist_window(saved, out, step, window, filenames):
    archive = saved / f'{step}-records-{SUFFIX}.tar.gz'
    partial = archive.with_suffix('.partial')
    result = out / step
    with tarfile.open(partial, 'x:gz', compresslevel=3) as bundle:
        paths = [out / 'build-identity.json', *out.glob(f'{window}.*'), result / 'runs.json']
        for filename in filenames:
            paths.extend(sorted(result.glob(f'*/{filename}')))
        for path in paths:
            if path.is_file():
                bundle.add(path, arcname=path.relative_to(out), recursive=False)
    partial.rename(archive)
    runs_file = result / 'runs.json'
    if runs_file.is_file():
        for row in json.loads(runs_file.read_text()):
            if row['returncode']:
                name = row['stream'].replace('/', '__') + '--' + row['arm'].replace(':', '-')
                log = result / f'{name}.log'
                if log.is_file():
                    with (saved / f'{step}-failed-workers-{SUFFIX}.log').open('a') as handle:
                        handle.write(f'{name}\n')
                        handle.writelines(log.read_text(errors='replace').splitlines(keepends=True)[-50:])


def main():
    registered, *argv = sys.argv[1:]
    spec = spec_from_file_location('registered_gate', registered)
    gate = module_from_spec(spec)
    spec.loader.exec_module(gate)
    selected = os.environ.pop('GQC_ENTRY_GATE_F_BLOCK')
    level = int(os.environ.pop('GQC_ENTRY_GATE_F_LEVEL'))
    if level not in gate.LEVELS:
        raise ValueError(f'unregistered grid level {level}')
    gate.LEVELS = (level,)
    notebook = os.environ.pop('GQC_ENTRY_GATE_F_NOTEBOOK')
    saved = Path(os.environ.pop('GQC_ENTRY_GATE_F_OUTPUT'))
    os.environ.pop('GQC_ENTRY_GATE_F_PYTHON')
    os.environ.pop('GQC_ENTRY_GATE_F_DISPATCH')
    gate.TREATMENTS = {selected: gate.TREATMENTS[selected]}
    run_window = gate.window

    @contextmanager
    def placed_window(ledger, node, name, output):
        step = f'{selected}-{name.rsplit("-", 1)[1]}'
        [gpu] = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=name,uuid,memory.total,driver_version,pci.bus_id', '--format=csv,noheader'],
            text=True,
        ).splitlines()
        model, uuid, memory, driver, pci = gpu.split(', ')
        gate.write(output / f'{name}.placement.json', {
            'label': LABEL, 'notebook': notebook, 'node': node, 'gpu_model': model, 'gpu_uuid': uuid,
            'gpu_memory': memory, 'driver': driver, 'pci': pci, 'utc': gate.utc(),
        })
        try:
            with run_window(ledger, node, name, output):
                yield
        finally:
            persist_window(saved, output, step, name, gate.RECORD_FILES)

    gate.window = placed_window
    sys.argv = [registered, *argv]
    gate.main()


if __name__ == '__main__':
    main()
