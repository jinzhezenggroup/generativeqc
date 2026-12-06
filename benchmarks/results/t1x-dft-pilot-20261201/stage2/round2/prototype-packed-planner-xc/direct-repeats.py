"""Capture the old-stack Direct repeat floor before Addendum 9 qualification."""

from __future__ import annotations

import importlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
stack = importlib.import_module("both-packed-stack-campaign")


def main():
    project, config, output = map(Path, sys.argv[1:4])
    revision = sys.argv[4]
    campaign = stack.Campaign(project, config, output, revision)
    results = []
    with campaign.commands:
        for level in stack.LEVELS:
            for frame in ("1941", "9"):
                (case,) = [
                    case for case in campaign.cases
                    if case["id"].endswith("rxn5941:" + frame)
                ]
                a, b = [
                    campaign.run(case, level, f"direct-L{level}-{frame}-off-{repeat}", {},
                                 mode="gqc-direct", trace=True)[0]
                    for repeat in (1, 2)
                ]
                stack.assert_work(a, b)
                result = dict(id=case["id"], level=level, delta=stack.compare(a, b),
                              bits={key: stack.json.dumps(a[key], sort_keys=True) ==
                                    stack.json.dumps(b[key], sort_keys=True)
                                    for key in ("energy", "ks_history", "forces")})
                results.append(result)
                stack.write(output / "direct-repeat-floor.json", results)


if __name__ == "__main__":
    main()
