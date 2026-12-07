"""Run six cold development calls for the rehearsal on pre-merge tree R; non-deciding."""

from datetime import datetime, timezone
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
from types import SimpleNamespace

LABEL = 'rehearsal on pre-merge tree R; non-deciding'
SUFFIX = 'rehearsal-on-pre-merge-tree-R-non-deciding'
IDS = ('t1x:C6H8O/rxn6795:56', 't1x:C7H12/rxn9584:663')
THREADS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')


def load_module(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def utc():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def idle_gpu():
    active = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True)
    if active.strip():
        raise ValueError(f'NB1 has active GPU compute processes: {active.strip()}')


def inputs(pilot, registered, scratch, reference, gate):
    manifest = registered / 'stage2/devset-v1.json'
    assert gate.digest(manifest) == gate.DEV_SHA
    source = gate.read(pilot / 'stage2/devset-v1/geometries.json')
    rows = {row['stream']: row for row in gate.read(manifest)['blocks']['dev']}
    prepared = {}
    basis = pilot / 'inputs/basis'
    orbital = basis / 'bse-6-31g_st_-v1.json.xz'
    auxiliary = basis / 'bse-def2-universal-jkfit-v1.json.xz'
    basis_hashes = {'orbital_basis_sha256': gate.digest(orbital), 'aux_basis_sha256': gate.digest(auxiliary)}
    for sid in IDS:
        stream = sid.split(':')[1]
        counted = [sample for sample in rows[stream]['samples'] if sample['id'] == sid]
        [sample] = counted
        entry = source[stream]
        xyz = entry['samples'][sid]
        assert len(xyz) == len(rows[stream]['symbols']) and entry['symbols'] == rows[stream]['symbols']
        assert entry['units'] == 'angstrom' and sid != entry['warmup']
        assert all(len(point) == 3 and all(map(math.isfinite, point)) for point in xyz)
        geom = scratch / f'{stream.replace("/", "__")}-geometry-{SUFFIX}.json'
        gate.write(geom, {stream: {'symbols': entry['symbols'], 'units': entry['units'], 'samples': {sid: xyz}}})
        from hashlib import sha256
        assert sha256(b''.join(struct.pack('<3d', *point) for point in xyz)).hexdigest() == sample['coord_sha256']
        ids = geom.with_suffix('.ids.txt')
        ids.write_text(sid + '\n')
        assert basis_hashes == reference[sid]['basis_hashes']
        prepared[sid] = dict(stream=stream, geometries=geom, ids=ids, coord_sha256=sample['coord_sha256'])
    return prepared, orbital, auxiliary


def run(pilot, registered, working, saved, placement, acceptance, reference_file):
    gate = load_module('frozen_gate', registered / 'stage2/phase-b/gate_run.py')
    guard = load_module('launch_guard', registered / 'remote/launch_streams_checked.py')
    for line in (registered / 'gate-inputs.sha256').read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        assert gate.digest(registered / name) == expected, name
    assert gate.digest(registered / 'stream/dft_stream.py') == gate.WORKER_SHA
    work = working / f'scf-spot-check-{SUFFIX}'
    work.mkdir()
    baseline_path = saved / f'container-baseline-{SUFFIX}.json'
    guard.capture_baseline(baseline_path)
    config = working / 'snapshot/campaign-config-g4p-latest.json'
    configuration = gate.read(config)
    _, baseline, configured = guard.check_config(config, baseline_path, 'gqc:df,gqc:direct')
    coordination = gate.read(placement)
    identity = gate.build_identity(SimpleNamespace(config=config, acceptance=acceptance,
                                                   revision=coordination['qualification']['revision']))
    assert all(identity[k] == coordination['qualification'][k] for k in ('library_sha256','native_source_identity'))
    gate.write(saved / f'build-identity-{SUFFIX}.json', dict(label=LABEL, **identity))
    [device] = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=name,uuid,driver_version,pci.bus_id', '--format=csv,noheader'],
        text=True,
    ).splitlines()
    model, uuid, driver, pci = device.split(', ')
    expected = coordination['placement']['tune']
    assert 'H100' in model and expected['notebook'] == 'NB1' and uuid == expected['gpu_uuid']
    launch = {**expected, 'gpu_model': model, 'driver': driver, 'pci': pci, 'label': LABEL}
    gate.write(saved / f'placement-{SUFFIX}.json', launch)
    reference = gate.read(reference_file)
    assert reference['label'] == LABEL
    prepared, orbital, auxiliary = inputs(pilot, registered, work, reference['cases'], gate)
    gates = gate.gate_file('dev', 3)
    assert gates == registered / 'stream/gates-measure-wb97x-l3-589b5c1.json'
    worker = registered / 'stream/dft_stream.py'
    exit_state = 0
    for sid in IDS:
        params = prepared[sid]
        for mode, repeat in (('df', 1), ('df', 2), ('direct', 1)):
            idle_gpu()
            short = sid.split(':')[1].split('/')[1] + f'-{mode}-{repeat}'
            out = work / f'{short}-{SUFFIX}'
            expected_env = {**configured['gqc'], 'CUPY_CACHE_DIR': f'{out}-cupy-cache',
                            'GENERATIVEQC_STATIONARY_CACHE': f'{out}-runtime-cache',
                            'GENERATIVEQC_JIT_SCCACHE_ROOT': f'{out}-jit-owners'}
            env = {**gate.clean_env(), **expected_env, 'THREADS': '1', **dict.fromkeys(THREADS, '1')}
            observed = guard.verify_environment(env, expected_env, baseline)
            assert all(observed[k] == v for k,v in guard.tracked(expected_env).items())
            argv = [configuration['interpreters']['gqc'], '-B', '-u', str(worker),
                    '--engine', 'gqc', '--method', 'wb97x', '--jk', mode, '--grid-level', '3',
                    '--geometries', str(params['geometries']), '--stream', params['stream'], '--ids', str(params['ids']),
                    '--orbital-basis', str(orbital), '--aux-basis', str(auxiliary), '--gates', str(gates), '--out', str(out)]
            started = utc()
            gate.write(saved / f'{short}-launch-{SUFFIX}.json',
                       {**launch, 'id': sid, 'jk': mode, 'attempt': repeat, 'utc': started, 'argv': argv,
                        'environment': observed, 'coord_sha256': params['coord_sha256']})
            error = None
            with (saved / f'{short}-controller-{SUFFIX}.log').open('x') as log:
                try:
                    code = subprocess.run(argv, env=env, cwd=configuration['source'], timeout=900,
                                          stdout=log, stderr=subprocess.STDOUT).returncode
                except subprocess.TimeoutExpired as exc:
                    code, error = 124, str(exc)
                except OSError as exc:
                    code, error = 1, str(exc)
            summary_path, records = out / 'summary.json', out / 'records.jsonl'
            summary = gate.read(summary_path) if summary_path.is_file() else None
            rows = [json.loads(line) for line in records.read_text().splitlines()] if records.is_file() else []
            row = None
            if rows:
                [row] = rows
                assert row['id'] == sid and row['role'] == 'production'
            if summary:
                assert summary['script_sha256'] == identity['worker_sha256']
                assert summary['library_sha256'] == identity['library_sha256']
                assert summary['settings']['properties'] == ['energy','forces'] and summary['warmup'] is None
            gate.write(saved / f'{short}-result-{SUFFIX}.json',
                       dict(label=LABEL, id=sid, jk=mode, attempt=repeat, returncode=code, error=error,
                            started=started, finished=utc(), row=row, summary=summary))
            exit_state |= int(bool(code or row is None or row['status'] != 'returned'))
    return exit_state


def main():
    pilot, registered, working, saved, coordination, acceptance, reference = map(Path, sys.argv[1:])
    saved.mkdir()
    start = utc()
    status = 1
    try:
        idle_gpu()
        status = run(pilot, registered, working, saved, coordination, acceptance, reference)
    finally:
        expected = json.loads(coordination.read_text())['placement']['tune']
        window = '\t'.join((start, utc(), expected['node'], expected['notebook'], 'scf-spot-check-' + SUFFIX, str(status)))
        (saved / f'window-{SUFFIX}.tsv').write_text(window + '\n')
        (saved / f'exit-{SUFFIX}.txt').write_text(str(status) + '\n')
    raise SystemExit(status)


if __name__ == '__main__':
    main()
