"""Entry gate on F. Write the coordination receipt only from passed build and qualification receipts.

Usage: python3 make-coordination-entry-gate-on-F.py ENTRY_GATE_DIR NB3_RECEIPTS NB1_NODE NB2_NODE OUTPUT
"""
import gzip
import json
from pathlib import Path
import sys

LABEL = 'entry gate on F'
SUFFIX = 'entry-gate-on-F'
REVISION = '5f8269e5c630855e07bde02e06caedecb14d4ffb'
IDENTITY = '50b5e8a04e177b0d93a8f0acf7f40d027be0c41ccd84a6689d6b410a7d9607c9'
DF_CAPS = {'energy_abs': 4e-08, 'force_component_abs': 5e-05}


def read(path):
    return json.loads(Path(path).read_text())


BUILD_DIRS = {'NB1': 'build', 'NB2': 'adopt-nb1'}  # NB2 executes the byte-identical NB1 snapshot


def build(entry, notebook):
    root = entry / notebook / BUILD_DIRS[notebook]
    assert (root / f'exit-{SUFFIX}.txt').read_text().strip() == '0', notebook
    receipt = read(root / f'build-{SUFFIX}.json')
    config = read(root / f'campaign-config-{SUFFIX}.json')
    readback = read(root / f'snapshot-native-readback-{SUFFIX}.json')
    assert receipt['status'] == 'BUILD_PASS_SCIENCE_NOT_RUN' and receipt['aot_audit'] == 'PASS', notebook
    assert config['source_revision'] == readback['revision'] == REVISION, notebook
    assert config['native_source_identity'] == receipt['native_source_identity'] == IDENTITY, notebook
    assert config['library_sha256'] == receipt['library_sha256'] == readback['sha256'], notebook
    gpu = [line for line in (root / f'placement-{SUFFIX}.txt').read_text().splitlines() if 'GPU-' in line]
    assert len(gpu) == 1, notebook
    uuid = [field.strip() for field in gpu[0].split(',') if field.strip().startswith('GPU-')]
    assert len(uuid) == 1, notebook
    versions = read(root / f'reference-environment-{SUFFIX}.json')['versions']
    return receipt['library_sha256'], uuid[0], versions


def qualification(receipts):
    saved = receipts / 'qualification'
    assert (saved / 'exit').read_text().strip() == '0'
    native = read(saved / 'native-F.json')
    assert native['revision'] == REVISION and native['native_identity'] == IDENTITY
    with gzip.open(saved / 'qualification.jsonl.gz', 'rt') as stream:
        rows = [json.loads(line) for line in stream]
    assert len(rows) == 42 and len({(row['level'], row['id']) for row in rows}) == 42
    maxima = dict.fromkeys(DF_CAPS, 0.0)
    for row in rows:
        assert 'error' not in row and not row['selection_differences'] and not row['trace_issues'], row['label']
        for key, cap in DF_CAPS.items():
            value = row['differences'][key]
            assert value <= cap, (row['label'], key, value)
            maxima[key] = max(maxima[key], value)
    return {'label': LABEL, 'status': 'PASS', 'revision': REVISION, 'library_sha256': native['sha256'],
            'native_source_identity': IDENTITY, 'calls': len(rows), 'caps': DF_CAPS, 'maxima': maxima,
            'notebook': 'NB3'}


def main():
    entry, receipts = Path(sys.argv[1]), Path(sys.argv[2])
    nodes = {'NB1': sys.argv[3], 'NB2': sys.argv[4]}
    output = Path(sys.argv[5])
    builds = {notebook: build(entry, notebook) for notebook in ('NB1', 'NB2')}
    libraries = {library for library, _, _ in builds.values()}
    assert len(libraries) == 1, builds
    library, = libraries
    qualified = qualification(receipts)
    # The qualification ran on a fresh build of F on NB3 at a different build path, so its library
    # SHA-256 differs; the native source identity must match (addenda 16-17: a fresh build of final master).
    assert qualified['native_source_identity'] == IDENTITY
    qualified['library_sha256_differs_from_gate_build'] = qualified['library_sha256'] != library
    assert builds['NB1'][2] == builds['NB2'][2]
    coordination = {
        'label': LABEL,
        'entry_gate_build': {'status': 'PASS', 'revision': REVISION, 'library_sha256': library,
                             'native_source_identity': IDENTITY, 'notebooks': ['NB1', 'NB2']},
        'qualification': qualified,
        'placement': {'tune': {'notebook': 'NB1', 'node': nodes['NB1'], 'gpu_uuid': builds['NB1'][1]},
                      'dev': {'notebook': 'NB2', 'node': nodes['NB2'], 'gpu_uuid': builds['NB2'][1]}},
        'reference_versions': {notebook: builds[notebook][2] for notebook in ('NB1', 'NB2')},
        'written_by': 'Claude (Codex sessions at usage limit)',
    }
    with output.open('x') as stream:
        json.dump(coordination, stream, indent=2)
        stream.write('\n')
    print(json.dumps(coordination, indent=2))


if __name__ == '__main__':
    main()
