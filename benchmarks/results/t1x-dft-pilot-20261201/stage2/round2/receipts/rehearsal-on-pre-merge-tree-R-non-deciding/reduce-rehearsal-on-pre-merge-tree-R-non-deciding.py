"""Join the placed block receipts and report the registered non-deciding rehearsal."""

import argparse
from datetime import datetime
from hashlib import file_digest
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path, PurePosixPath
import tarfile

LABEL = 'rehearsal on pre-merge tree R; non-deciding'
SUFFIX = 'rehearsal-on-pre-merge-tree-R-non-deciding'
STEPS = ('tune-l3', 'tune-l5', 'dev-l3', 'dev-l5')


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def join(archives, root):
    root.mkdir()
    identities, placements, windows = {}, {}, {}
    for archive in archives:
        step = archive.name.removesuffix(f'-records-{SUFFIX}.tar.gz')
        if step not in STEPS or step in identities:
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
    if set(identities) != set(STEPS):
        raise ValueError('missing gate window archives')
    first = identities[STEPS[0]]
    for step, build in identities.items():
        if any(build[k] != first[k] for k in ('revision', 'native_source_identity', 'library_sha256', 'worker_sha256')):
            raise ValueError(f'build or worker identity changed in {step}')
    write(root / 'build-identity.json', first)
    write(root.parent / f'joined-window-identities-{SUFFIX}.json', dict(label=LABEL, identities=identities,
                                                                       placements=placements, windows=windows))


def report(root, frozen, reduced, output):
    pilot = Path(__file__).resolve().parents[4]
    spec = spec_from_file_location('final_routes', pilot / 'stage2/round2/notebook-prep/final-route-report.py')
    routes = module_from_spec(spec)
    spec.loader.exec_module(routes)
    build = read(root / 'build-identity.json')
    joined = read(root.parent / f'joined-window-identities-{SUFFIX}.json')
    gate = read(reduced / 'gate-result.json')
    ratios, engagement, environments = {}, {}, {}
    for step in STEPS:
        block, level = step.split('-l')
        estimate = read(reduced / f'{step}-estimate.json')
        agreement = read(reduced / f'{step}-agreement.json')
        caps = read(frozen / f'stream/caps-measure-wb97x-l{level}-589b5c1.json')['caps']
        ratios[step] = {}
        for arm, criterion in gate['criteria'][step].items():
            ratio = estimate['ratios'].get(f'gqc-{arm}_over_gpu4pyscf-{arm}__throughput')
            ratios[step][arm] = {**criterion, 'throughput_ratio': ratio, 'caps': caps[arm],
                                 'agreement': {key: agreement[arm][key] for key in ('n', 'energy_max_abs', 'force_component_max_abs')}}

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
            if summary['engine'] == 'gqc':
                rows.extend(routes.read_worker_run(directory, build, step))
            elif summary['engine'] == 'gpu4pyscf':
                reference.setdefault('gpu4pyscf-' + summary['jk'], 0)
                with (directory / 'records.jsonl').open() as stream:
                    reference['gpu4pyscf-' + summary['jk']] += sum(json.loads(line)['role'] == 'production' for line in stream)
        engagement[step] = routes.summarize(rows)
        for item in engagement[step]:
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
                for flag in (*routes.COMPACT_COUNTS, 'c_descent_below_8192')
            }
        engagement[step].extend(dict(arm=arm, attempted=count, counts=None,
                                     reason='native GQC controls do not apply to this engine')
                                for arm, count in sorted(reference.items()))
    receipt = {**joined, 'label': LABEL, 'revision': build['revision'], 'ratios': ratios, 'gate': gate,
               'engagement': engagement, 'launch_environments': environments}
    write(output, receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    assembly = actions.add_parser('join')
    assembly.add_argument('root', type=Path)
    assembly.add_argument('archives', type=Path, nargs=4)
    analysis = actions.add_parser('report')
    for key in ('root', 'frozen', 'analysis', 'output'):
        analysis.add_argument(key, type=Path)
    args = parser.parse_args()
    if args.action == 'join':
        join(args.archives, args.root)
    else:
        report(args.root, args.frozen, args.analysis, args.output)


if __name__ == '__main__':
    main()
