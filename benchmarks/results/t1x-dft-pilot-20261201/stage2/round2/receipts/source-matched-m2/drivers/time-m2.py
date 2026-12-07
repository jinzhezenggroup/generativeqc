"""Run the declared alternating cold complete calls with the D10 repeat rule."""

from collections import Counter
from contextlib import ExitStack
from importlib import import_module
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
matched = import_module("source-matched")


def main():
    project, builds, out, declaration_path, qualification = map(Path, sys.argv[1:])
    plan = matched.read(declaration_path)
    if tuple(plan["arms"]) != ("M2", "C2"):
        raise ValueError("the C-alone declaration requires M2 and C2")
    expected = [(level, row["id"]) for level in matched.stack.LEVELS for row in plan["controls"]]
    qualification_path = qualification / "qualification.jsonl"
    oracle_path = qualification / "oracles.json"
    if (matched.digest(qualification_path) != plan["qualification_sha256"]
            or matched.digest(oracle_path) != plan["oracles_sha256"]):
        raise ValueError("qualification or oracle bytes differ from the pushed declaration")
    qualified = matched.rows(qualification_path)
    refs = matched.read(oracle_path)
    if ([(row["level"], row["id"]) for row in qualified] != expected
            or [(row["level"], row["id"]) for row in refs] != expected
            or any(tuple(r["arms"]) != ("M2", "C2") for r in qualified)):
        raise ValueError("the declared stack has not passed its full device qualification")
    oracles = {(row["level"], row["id"]): row["record"] for row in refs}
    stages = {
        (row["level"], row["id"]): row["arms"] for row in qualified
    }
    labels = list(plan["arms"])
    pairs = [("M2", "C2")]
    out.mkdir()
    campaigns = matched.make_campaigns(project, builds, out, plan, labels)
    with (out / "paired-records.jsonl").open("x", buffering=1) as sink, ExitStack() as contexts:
        for campaign in campaigns.values():
            contexts.enter_context(campaign.commands)
        for level in matched.stack.LEVELS:
            offsets = Counter()
            for index, case in enumerate(plan["controls"]):
                role, key = case["role"], (level, case["id"])
                rule = plan["repeat_rule"][role]
                if (rule["minimum"], rule["maximum"], rule["arms"], rule["adaptive_pairs"]) != (
                    3, 7, labels, [list(values) for values in pairs],
                ):
                    raise ValueError("unexpected declared repeat count or contrast")
                offset = offsets[role]
                offsets[role] += 1
                caps = campaigns["M2"].caps(level, "df")
                rounds = []
                for repeat in range(rule["maximum"]):
                    order = matched.run_order(labels, offset + repeat)
                    raw = {}
                    for arm in order:
                        tag = f"L{level}-{index:02d}-r{repeat}-{arm}"
                        row, _ = campaigns[arm].run(case, level, tag, {})
                        raw[arm] = matched.observe_plain(row, oracles[key], caps, role, arm)
                        phase = stages[key][arm]
                        if (row["fock_builds"] != phase["physical_fock_builds"]
                                or row["iterations"] != phase["iterations"]
                                or row["grid_points"] != phase["grid_points"]):
                            raise ValueError(f"{tag} physical work changed since qualification")
                    before, after = raw["M2"], raw["C2"]
                    matched.stack.assert_work(before, after)
                    if any(before[name] != after[name] for name in ("grid_points", "executed_backend")):
                        raise ValueError(f"{case['id']} L{level}: grid size or backend changed")
                    delta = matched.stack.compare(after, before)
                    if any(delta[k] > cap for k, cap in caps.items()):
                        raise ValueError(f"plain paired call exceeds caps: {case['id']} L{level} {delta}")
                    rounds.append({"n": repeat, "order": order, "records": raw})
                    if matched.repeat_complete(rounds, pairs, rule["minimum"]):
                        break
                sink.write(json.dumps({**case, "level": level, "rounds": rounds}, allow_nan=False) + "\n")
                print(f"PASS L{level}-{index:02d} {case['id']} {len(rounds)} rounds", flush=True)


if __name__ == "__main__":
    main()
