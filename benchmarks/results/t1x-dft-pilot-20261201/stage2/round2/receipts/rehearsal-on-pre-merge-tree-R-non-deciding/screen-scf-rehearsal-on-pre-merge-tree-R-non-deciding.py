"""Screen recorded production pairs in the rehearsal on pre-merge tree R; non-deciding."""

import argparse
from hashlib import file_digest
import json
import math
from pathlib import Path, PurePosixPath
import tarfile

LABEL = 'rehearsal on pre-merge tree R; non-deciding'
SUFFIX = 'rehearsal-on-pre-merge-tree-R-non-deciding'
STEPS = {'tune-l3': ('df', 'direct'), 'tune-l5': ('df', 'direct'), 'dev-l3': ('df',), 'dev-l5': ('df',)}
ENERGY_BOUND = 1e-6
CYCLE_MULTIPLIER = 1.5
CYCLE_OFFSET = 5


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def records(archive, step, build):
    with tarfile.open(archive) as bundle:
        for item in bundle:
            path = PurePosixPath(item.name)
            if len(path.parts) != 3 or path.parts[0] != step or path.name != 'records.jsonl':
                continue
            summary = json.load(bundle.extractfile(str(path.with_name('summary.json'))))
            assert summary['script_sha256'] == build['worker_sha256'], item.name
            if summary['engine'] == 'gqc':
                assert summary['library_sha256'] == build['library_sha256'], item.name
            assert summary['method'] == 'wb97x', item.name
            assert summary['jk'] in STEPS[step], item.name
            for line in bundle.extractfile(item):
                row = json.loads(line)
                if row['role'] == 'production':
                    yield summary['engine'], summary['jk'], row


def screen(gqc, gpu, ids):
    flagged, missing_energy, missing_iterations = [], [], []
    for sid in sorted(ids):
        target, reference = gqc[sid], gpu[sid]
        energies = (target.get('energy'), reference.get('energy'))
        iterations, cycles = target.get('iterations'), reference.get('cycles')
        delta_energy = iteration_limit = None
        if all(type(value) in (int, float) and math.isfinite(value) for value in energies):
            delta_energy = energies[0] - energies[1]
        else:
            missing_energy.append(sid)
        if type(iterations) is int and type(cycles) is int and min(iterations, cycles) >= 0:
            iteration_limit = CYCLE_MULTIPLIER * cycles + CYCLE_OFFSET
        else:
            missing_iterations.append(sid)
        energy_flag = delta_energy is not None and abs(delta_energy) > ENERGY_BOUND
        iteration_flag = iteration_limit is not None and iterations > iteration_limit
        if energy_flag or iteration_flag:
            flagged.append(dict(id=sid, delta_energy_Eh=delta_energy, energy_flag=energy_flag,
                                gqc_iterations=iterations, gpu4pyscf_cycles=cycles, iteration_limit=iteration_limit,
                                iteration_flag=iteration_flag, gqc_converged=target.get('G1_converged'),
                                gpu4pyscf_converged=reference.get('G1_converged'),
                                gqc_route=target.get('range_exchange_route')))
    return dict(counted_pairs=len(ids), energy_flags=sum(row['energy_flag'] for row in flagged),
                iteration_flags=sum(row['iteration_flag'] for row in flagged),
                both_flags=sum(row['energy_flag'] and row['iteration_flag'] for row in flagged),
                missing_energy=missing_energy, missing_iterations=missing_iterations, flagged=flagged)


def collect(archives, receipt):
    result = {}
    for archive in archives:
        step = archive.name.removesuffix(f'-records-{SUFFIX}.tar.gz')
        if step not in STEPS or step in result:
            raise ValueError(f'invalid or duplicate window {archive.name}')
        summary = read(receipt / f'{step}-summary-{SUFFIX}.json')
        expected_sha = summary['windows'][step]['archive_sha256']
        build = summary['identities'][step]
        if digest(archive) != expected_sha:
            raise ValueError(f'archive differs from the frozen reduction of {step}')
        arms = {(engine, jk): {} for engine in ('gqc','gpu4pyscf') for jk in STEPS[step]}
        for engine, jk, row in records(archive, step, build):
            arm = arms[engine,jk]
            sid = row['id']
            if sid in arm:
                raise ValueError(f'duplicate production record {step}, {engine}-{jk}, {sid}')
            arm[sid] = row
        result[step] = {'archive_sha256': expected_sha, **build, 'arms': {}}
        for jk in STEPS[step]:
            gqc, gpu = (arms[engine,jk] for engine in ('gqc','gpu4pyscf'))
            expected = {row['arm']: row['attempted'] for row in summary['engagement'][step]}
            if gqc.keys() != gpu.keys() or len(gqc) != expected[f'gqc-{jk}'] or len(gpu) != expected[f'gpu4pyscf-{jk}']:
                raise ValueError(f'production coverage differs from the frozen reduction of {step}, {jk}')
            result[step]['arms'][jk] = screen(gqc, gpu, gqc.keys())
    return result


def markdown(result):
    lines = [f'# SCF-state screen for the {LABEL}', '',
             'The screen pairs production records by structure and J/K treatment. It flags |ΔE| > 1e-6 Eh or '
             'GenerativeQC iterations > 1.5 × GPU4PySCF cycles + 5. ΔE is GenerativeQC minus GPU4PySCF. '
             'The screen uses each engine’s original worker records and iteration counters.', '',
             '| Window | J/K | Pairs | Energy flag | Iteration flag | Both | Missing energy | Missing count |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for step in STEPS:
        if step not in result:
            continue
        for jk, row in result[step]['arms'].items():
            lines.append(f'| {step} | {jk} | {row["counted_pairs"]} | {row["energy_flags"]} | '
                         f'{row["iteration_flags"]} | {row["both_flags"]} | {len(row["missing_energy"])} | '
                         f'{len(row["missing_iterations"])} |')
    for step in STEPS:
        if step not in result:
            continue
        for jk, row in result[step]['arms'].items():
            lines.extend(('', f'## {step} {jk}', ''))
            if not row['flagged']:
                lines.append('Zero configurations flagged.')
                continue
            lines.extend(('| Structure | ΔE (Eh) | GenerativeQC iterations | GPU4PySCF cycles | Limit | Flag |',
                          '| --- | ---: | ---: | ---: | ---: | --- |'))
            for item in row['flagged']:
                flags = ', '.join(name for field, name in (('energy_flag','Energy'),('iteration_flag','Iterations'))
                                  if item[field])
                delta = item['delta_energy_Eh']
                delta = f'{delta:+.9g}' if delta is not None else '—'
                lines.append(f'| `{item["id"]}` | {delta} | {item["gqc_iterations"]} | {item["gpu4pyscf_cycles"]} '
                             f'| {item["iteration_limit"]} | {flags} |')
    lines.extend(('', f'[Exact screen records and archive provenance](scf-screen-{SUFFIX}.json)', ''))
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('receipt', type=Path)
    parser.add_argument('archives', type=Path, nargs='+')
    args = parser.parse_args()
    result = collect(args.archives, args.receipt)
    data = dict(label=LABEL, absolute_energy_bound_Eh=ENERGY_BOUND, cycle_multiplier=CYCLE_MULTIPLIER,
                cycle_offset=CYCLE_OFFSET, windows=result)
    (args.receipt / f'scf-screen-{SUFFIX}.json').write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    (args.receipt / f'SCF-SCREEN-{SUFFIX}.md').write_text(markdown(result))


if __name__ == '__main__':
    main()
