"""Rehearsal on pre-merge tree R; non-deciding. Relink NB2 from matched archives."""

from datetime import datetime, timezone
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

SUFFIX = 'rehearsal-on-pre-merge-tree-R-non-deciding'
LABEL = 'rehearsal on pre-merge tree R; non-deciding'


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open('x') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def verify(path, expected):
    actual = [path.stat().st_size, digest(path)]
    if actual != expected:
        raise ValueError(f'unexpected input {path}: {actual}')


def link(work, bundle, saved, project):
    build = work / 'active/build'
    snapshot = work / 'snapshot'
    original = bundle / 'NB2/build'
    archives = bundle / f'common-link-inputs-{SUFFIX}'
    plan = read(bundle / f'host-link-plan-{SUFFIX}.json')
    command = bundle / 'NB2' / f'host-link-command-{SUFFIX}.txt'
    if digest(command) != plan['command_sha256']:
        raise ValueError('the final host link command differs from the original command')
    original_build = read(original / f'build-{SUFFIX}.json')
    nb1 = read(bundle / 'NB1/build' / f'snapshot-native-readback-{SUFFIX}.json')
    config = read(snapshot / 'campaign-config.json')
    assert original_build['source']['revision'] == nb1['revision']
    assert original_build['native_source_identity'] == nb1['native_identity']
    assert original_build['aot_audit'] == 'PASS'
    env = {**os.environ, **config['environment']}
    provider = project.parent / 'h100-portability/20261027-fd06/env/lib/python3.11/site-packages/scipy_openblas32/lib'
    env['LD_LIBRARY_PATH'] = f'{provider}:/opt/generativeqc-reuse/cuda-12.9/lib64:/opt/generativeqc-reuse/cuda-12.9/targets/x86_64-linux/lib'
    env['PYTHONPATH'] = f'{work}/active/source:{work}/active/source/python'
    for path, expected in plan['inputs'].items():
        verify(archives / path, expected)
        verify(build / path, plan['nb2_original_inputs'][path])
    existing = build / Path(nb1['library']).name
    assert digest(existing) == original_build['library_sha256']
    backups = work / 'original-link-inputs'
    backups.mkdir()
    replaced = []
    candidate = snapshot / 'build' / (existing.name + '.relink-candidate')
    try:
        for name in (*plan['inputs'], existing.name):
            path, backup = build / name, backups / name
            backup.parent.mkdir(parents=True, exist_ok=True)
            path.rename(backup)
            replaced.append((path, backup))
            if name in plan['inputs']:
                shutil.copy2(archives / name, path)
        with (saved / f'host-link-{SUFFIX}.log').open('x') as log:
            subprocess.run(['/bin/bash', '-e', '-c', command.read_text()], env=env, cwd=build,
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300)
        actual = digest(existing)
        if actual != nb1['sha256']:
            raise ValueError(f'NB2 relink SHA-256 {actual} differs from NB1 {nb1["sha256"]}')
        (audit,) = [list(row['argv']) for row in original_build['stages'] if row['name'] == 'aot-audit']
        audit[audit.index('--output') + 1] = str(saved / f'aot-audit-{SUFFIX}.json')
        with (saved / f'aot-audit-{SUFFIX}.log').open('x') as log:
            subprocess.run(audit, env=env, cwd=work / 'active/source', stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=600)
        shutil.copy2(existing, candidate)
        assert digest(candidate) == actual
    finally:
        for path, backup in reversed(replaced):
            backup.replace(path)
    target = snapshot / 'build' / existing.name
    assert digest(target) == original_build['library_sha256']
    os.link(target, backups / (existing.name + '.snapshot'))
    candidate.replace(target)
    archived = project / 'stage2/round2/add14-source-matched/bundle-v4'
    python = config['interpreters']['gqc']
    config_path = snapshot / 'campaign-config-g4p-latest.json'
    config_candidate = config_path.with_suffix('.relink-candidate')
    subprocess.run([python, '-I', '-B', archived / 'make_campaign_config_v2.py', snapshot,
                    project / 'g4p-latest-20261202/site', config_candidate], check=True)
    config_candidate.replace(config_path)
    observed = subprocess.check_output([python, '-I', '-B', archived / 'arm_exec.py', config_path, 'gqc',
                                        work / 'relink-identity-cache', archived / 'verify_build.py', config_path,
                                        nb1['revision']], text=True, timeout=120)
    if json.loads(observed) != nb1:
        raise ValueError('NB2 snapshot readback differs from NB1 after relinking')
    (saved / f'snapshot-native-readback-{SUFFIX}.json').write_text(observed)
    shutil.copy2(config_path, saved / f'campaign-config-{SUFFIX}.json')
    with (saved / f'reference-environment-{SUFFIX}.json').open('x') as out:
        subprocess.run([python, '-I', '-B', bundle / f'reference-environment-{SUFFIX}.py', config_path],
                       stdout=out, check=True, timeout=120)
    write(saved / f'build-{SUFFIX}.json', {**original_build, 'library_sha256': actual, 'aot_audit': 'PASS',
          'relink': {'label': LABEL, 'link_inputs_from': 'NB1', 'prior_library_sha256': original_build['library_sha256'],
                     'command_sha256': plan['command_sha256'], 'inputs': plan['inputs'], 'aot_audit_argv': audit}})


def main():
    work, bundle, saved, project = map(Path, sys.argv[1:5])
    node, notebook = sys.argv[5:]
    saved.mkdir()
    start = datetime.now(timezone.utc)
    status = 1
    try:
        device = subprocess.check_output(['nvidia-smi', '--query-gpu=name,uuid,memory.total,driver_version',
                                          '--format=csv,noheader'], text=True)
        (saved / f'placement-{SUFFIX}.txt').write_text(f'{LABEL}\n{notebook}\n{node}\n{start.isoformat()}\n{device}')
        if subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip():
            raise RuntimeError('a GPU worker was already running in the NB2 window')
        link(work, bundle, saved, project)
        status = 0
    finally:
        end = datetime.now(timezone.utc)
        window = [start.strftime('%Y-%m-%dT%H:%M:%SZ'), end.strftime('%Y-%m-%dT%H:%M:%SZ'),
                  node, notebook, 'relink-' + SUFFIX, str(status)]
        (saved / f'window-{SUFFIX}.tsv').write_text('\t'.join(window) + '\n')
        (saved / f'exit-{SUFFIX}.txt').write_text(str(status) + '\n')


if __name__ == '__main__':
    main()
