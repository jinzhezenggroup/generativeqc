"""Rehearsal on pre-merge tree R; non-deciding. Recheck the 42 ACB controls."""

from importlib import import_module
import json
from pathlib import Path
import sys

LABEL = 'rehearsal on pre-merge tree R; non-deciding'
CAPS = {'energy_abs': 4e-8, 'force_component_abs': 5e-5}


def compare_acb(observed, qualified):
    fields = ('planner', 'tiles', 'factors', 'force_erf', 'executed_erf_panel', 'binding', 'decisions')
    changed = [name for name in fields if observed[name] != qualified[name]]
    for key in ('route', 'iterations', 'fock_builds', 'converged', 'bad_gates'):
        if observed['endpoint'][key] != qualified['endpoint'][key]:
            changed.append(f'endpoint.{key}')
    return changed


def main():
    project, drivers, work, config, reference, out = map(Path, sys.argv[1:])
    sys.path.insert(0, str(drivers))
    sm = import_module('source-matched')
    plan = sm.read(drivers / 'declared-timing.json')
    assert sm.digest(drivers / 'dft_stream.py') == plan['worker_sha256'] == sm.WORKER_SHA
    assert sm.digest(drivers / 'registered-cohort.json') == plan['cohort_sha256']
    previous = sm.read(drivers / 'prior-engagement.json.gz')
    assert sm.digest(drivers / 'prior-engagement.json.gz') == plan['prior_qualification_sha256']
    assert not previous['errors']

    def indexed(rows):
        result = {(row['level'], row['id']): row for row in rows}
        wanted = {(level, case['id']) for level in plan['levels'] for case in plan['controls']}
        assert len(result) == len(rows) == len(wanted) == 42 and result.keys() == wanted
        return result

    previous = indexed(previous['cases'])
    d10 = indexed(sm.read(drivers / 'd10-qualification.json.gz'))
    acb = indexed(sm.read(reference))
    configuration = sm.read(config)
    revision = configuration['source_revision']
    campaign = sm.stack.Campaign(project, config, work, revision)
    sm.qualification.old.check_config(campaign)
    assert campaign.cases == plan['controls']
    for arm in ('gqc', 'gpu4pyscf'):
        settings = {**configuration['environment'], **configuration['arm_environment'][arm]}
        assert not any('TRACE' in key or key.startswith('S2R2_') for key in settings)
    results = []
    with campaign.commands:
        for level in sm.stack.LEVELS:
            caps = campaign.caps(level, 'df')
            assert caps == CAPS, caps
            for index, case in enumerate(campaign.cases):
                key = (level, case['id'])
                tag = f'L{level}-{index:02d}'
                oracle = campaign.oracle(case, level, tag + '-oracle')
                row, directory = campaign.run(case, level, tag, {}, trace=True)
                endpoint = sm.stack.split.pair_record(row, oracle, caps, case['role'])
                observed = sm.inspect(row, directory, endpoint, previous[key], d10[key], 'ACB')
                qualified = acb[key]['arms']['ACB']
                # The archived JSON normalizes tuples in the planner to arrays.
                observed = json.loads(json.dumps(observed, allow_nan=False))
                changed = compare_acb(observed, qualified)
                with (out / 'qualification-controls-rehearsal-on-pre-merge-tree-R-non-deciding.jsonl').open('a') as stream:
                    stream.write(json.dumps(dict(label=LABEL, level=level, **case, caps=caps,
                                                 differs_from_acb=changed, reference=oracle, r=observed),
                                            allow_nan=False) + '\n')
                if changed:
                    raise ValueError(f'{tag} {case["id"]} differs from ACB on {changed}; see the control receipt')
                results.append(observed)
                print(f'PASS {tag} {case["id"]} matches ACB', flush=True)
    summary = dict(label=LABEL, status='PASS', revision=revision,
                   library_sha256=configuration['library_sha256'],
                   native_source_identity=configuration['native_source_identity'], calls=len(results),
                   caps=CAPS, qualified_acb_sha256=sm.digest(reference),
                   maxima={k: max(row['endpoint']['delta'][k] for row in results) for k in CAPS})
    assert len(results) == 42
    sm.dump(out / 'qualification-result-rehearsal-on-pre-merge-tree-R-non-deciding.json', summary)


if __name__ == '__main__':
    main()
