"""Join and summarize the registered entry gate on F receipts."""

import argparse
from datetime import datetime
from hashlib import file_digest
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path, PurePosixPath
import tarfile

LABEL = 'entry gate on F'
SUFFIX = 'entry-gate-on-F'
STEPS = ('tune-l3', 'tune-l5', 'dev-l3', 'dev-l5')
A_AND_C = ('a_full_range_selected', 'a_erf_selected', 'c_scf_tile_8192',
           'c_matched_force_tile_8192', 'c_indexed_vxc', 'c_descent_below_8192')
FOCUS_IDS = frozenset(('t1x:C6H8O/rxn6795:56', 't1x:C7H12/rxn9584:663'))


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def join(archives, root, steps):
    root.mkdir()
    identities, placements, windows = {}, {}, {}
    for archive in archives:
        step = archive.name.removesuffix(f'-records-{SUFFIX}.tar.gz')
        if step not in steps or step in identities:
            raise ValueError(f'unexpected or duplicate archive {archive.name}')
        block, level = step.split('-')
        with tarfile.open(archive) as bundle:
            seen = set()
            for item in bundle:
                path = PurePosixPath(item.name)
                if not item.isfile() or path.is_absolute() or '..' in path.parts or path in seen:
                    raise ValueError(f'invalid archive entry {item.name}')
                seen.add(path)
                if path == PurePosixPath('build-identity.json'):
                    identities[step] = json.load(bundle.extractfile(item))
                elif (len(path.parts) == 1 and path.name.startswith('gate-') and f'-{block}-{level}.' in path.name
                      or len(path.parts) in (2, 3) and path.parts[0] == step
                      and path.name in ('runs.json', 'records.jsonl', 'summary.json')):
                    bundle.extract(item, root, filter='data')
                else:
                    raise ValueError(f'unexpected archive entry {item.name}')
        placement_path, = root.glob(f'gate-*-{step}.placement.json')
        placements[step] = read(placement_path)
        window, = root.glob(f'gate-*-{step}.window')
        start, end, node, _, status = window.read_text().rstrip().split('\t')
        if node != placements[step]['node'] or not placements[step]['gpu_uuid'].startswith('GPU-'):
            raise ValueError(f'{step} window placement differs from the launch receipt')
        seconds = (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()
        windows[step] = dict(start=start, end=end, exit=int(status), seconds=seconds, h100_card_hours=seconds / 3600,
                             archive_sha256=digest(archive))
    if set(identities) != set(steps):
        raise ValueError('missing gate window archives')
    first = identities[steps[0]]
    for step, build in identities.items():
        if any(build[k] != first[k] for k in ('revision', 'native_source_identity', 'library_sha256', 'worker_sha256')):
            raise ValueError(f'build or worker identity changed in {step}')
    for block in ('tune', 'dev'):
        devices = {(row['node'], row['gpu_uuid']) for name, row in placements.items() if name.startswith(block)}
        if len(devices) > 1:
            raise ValueError(f'{block} used different notebook devices between its registered grids')
    write(root / 'build-identity.json', first)
    write(root.parent / f'joined-window-identities-{SUFFIX}.json', dict(label=LABEL, identities=identities,
                                                                       placements=placements, windows=windows))


def report(root, frozen, reduced, output, steps):
    pilot = Path(__file__).resolve().parents[4]
    spec = spec_from_file_location('final_routes', pilot / 'stage2/round2/notebook-prep/final-route-report.py')
    routes = module_from_spec(spec)
    spec.loader.exec_module(routes)
    build = read(root / 'build-identity.json')
    joined = read(root.parent / f'joined-window-identities-{SUFFIX}.json')
    gate = read(reduced / 'gate-result.json')
    ratios, engagement, environments, focus, missing_selection = {}, {}, {}, {}, {}
    for step in steps:
        block, level = step.split('-l')
        estimate = read(reduced / f'{step}-estimate.json')
        agreement = read(reduced / f'{step}-agreement.json')
        caps = read(frozen / f'stream/caps-measure-wb97x-l{level}-589b5c1.json')['caps']
        ratios[step], focus[step], missing_selection[step] = {}, {}, {}
        for arm, criterion in gate['criteria'][step].items():
            ratio = estimate['ratios'].get(f'gqc-{arm}_over_gpu4pyscf-{arm}__throughput')
            ratios[step][arm] = {**criterion, 'throughput_ratio': ratio, 'caps': caps[arm],
                                 'agreement': {key: agreement[arm][key] for key in ('n', 'energy_max_abs', 'force_component_max_abs')},
                                 'exceedance_deltas': {sid: agreement[arm]['per_structure'][sid]
                                                      for sid in criterion['exceedances']}}
            missing_selection[step][arm] = read(reduced / f'{step}-gqc-{arm}-execution-missing.json')

        environment_file, = root.glob(f'gate-*-{step}.environment.jsonl')
        with environment_file.open() as stream:
            baseline, *launched = (json.loads(line) for line in stream)
        ledger = read(root / step / 'runs.json')
        launches = [(row['stream'], row['arm']) for row in launched]
        expected = [(row['stream'], row['arm'].replace(':', '-')) for row in ledger]
        if launches != expected:
            raise ValueError(f'{step} launch environment and process ledgers differ')
        environments[step] = dict(sha256=digest(environment_file), processes=len(launches),
                                  container_baseline=baseline['container_baseline'])

        rows = []
        reference = {}
        for directory in sorted((root / step).iterdir()):
            if not directory.is_dir():
                continue
            summary = read(directory / 'summary.json')
            if summary['script_sha256'] != build['worker_sha256']:
                raise ValueError(f'{directory} was recorded by a different worker')
            if block == 'dev':
                arm_name = summary['engine'] + '-' + summary['jk']
                for line in (directory / 'records.jsonl').read_text().splitlines():
                    row = json.loads(line)
                    if row['role'] == 'production' and row['id'] in FOCUS_IDS:
                        values = focus[step].setdefault(row['id'], {})
                        if arm_name in values:
                            raise ValueError(f'duplicate focus record {step}, {arm_name}, {row["id"]}')
                        values[arm_name] = {k: row.get(k) for k in ('energy', 'iterations', 'cycles', 'G1_converged',
                                                                     'passed', 'range_exchange_route')}
            if summary['engine'] == 'gqc':
                rows.extend(routes.read_worker_run(directory, build, step))
            elif summary['engine'] == 'gpu4pyscf':
                reference.setdefault('gpu4pyscf-' + summary['jk'], 0)
                with (directory / 'records.jsonl').open() as stream:
                    reference['gpu4pyscf-' + summary['jk']] += sum(json.loads(line)['role'] == 'production' for line in stream)
        if block == 'dev' and (focus[step].keys() != FOCUS_IDS or
                               any(values.keys() != {'gqc-df', 'gpu4pyscf-df'} for values in focus[step].values())):
            raise ValueError(f'{step} is missing a registered focus record')
        engagement[step] = routes.summarize(rows)
        for item in engagement[step]:
            item['counts'] = {name: item['counts'].get(name) for name in A_AND_C}
            item['not_engaged_by_envelope'] = {name: v for name, v in item['not_engaged_by_envelope'].items()
                                                if name in A_AND_C}
            observed = [row for row in rows if row['role'] == 'production' and row['arm'] == item['arm'] and row['observed']]
            item['inside_envelope_observed'] = sum(row['shared_gate_eligible'] is True for row in observed)
            item['outside_envelope_observed'] = sum(row['shared_gate_eligible'] is False for row in observed)
            item['engagement_by_envelope'] = {
                flag: {
                    envelope: {
                        'engaged': sum(row['engaged'][flag] for row in observed if row['shared_gate_eligible'] is eligible),
                        'not_engaged': sum(not row['engaged'][flag] for row in observed if row['shared_gate_eligible'] is eligible),
                    }
                    for envelope, eligible in (('inside', True), ('outside', False))
                }
                for flag in A_AND_C
            }
        engagement[step].extend(dict(arm=arm, attempted=count, counts=None,
                                     reason='native GQC controls do not apply to this engine')
                                for arm, count in sorted(reference.items()))
    receipt = {**joined, 'label': LABEL, 'revision': build['revision'], 'ratios': ratios, 'gate': gate,
               'engagement': engagement, 'launch_environments': environments, 'focus_cases': focus,
               'missing_execution_selection_ids': missing_selection}
    write(output, receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    assembly = actions.add_parser('join')
    assembly.add_argument('root', type=Path)
    assembly.add_argument('archives', type=Path, nargs='+')
    assembly.add_argument('--grid', choices=STEPS)
    analysis = actions.add_parser('report')
    for key in ('root', 'frozen', 'analysis', 'output'):
        analysis.add_argument(key, type=Path)
    analysis.add_argument('--grid', choices=STEPS)
    args = parser.parse_args()
    steps = (args.grid,) if args.grid else STEPS
    if args.action == 'join':
        join(args.archives, args.root, steps)
    else:
        report(args.root, args.frozen, args.analysis, args.output, steps)


if __name__ == '__main__':
    main()
