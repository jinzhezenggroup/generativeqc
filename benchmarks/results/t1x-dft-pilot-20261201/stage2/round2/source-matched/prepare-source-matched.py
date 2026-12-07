"""Prepare the immutable notebook bundle from archived drivers and PR trees."""

from csv import DictReader
from hashlib import file_digest
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import shutil
import sys


WORKER_SHA = "75930d71ef69cc03e081812f8f733f42d6114d24a24f1ec5e563e522febb44a2"
PILOT = Path(__file__).resolve().parents[3]
ROUND2 = PILOT / "stage2/round2"
RECEIPTS = ROUND2 / "receipts"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def copy(source, target, filenames):
    for name in filenames:
        shutil.copyfile(source / name, target / name)


def previous_repeats(path, label, count):
    result = {level: [] for level in ("3", "5")}
    with path.open() as stream:
        for row in DictReader(stream, delimiter="\t"):
            if label is None or row["arm"] == label:
                result[row["level"]].append(int(row[count]))
    return {key: {"records": len(nums), "max_rounds": max(nums)} for key, nums in result.items()}


def main():
    prior, bundle = map(Path, sys.argv[1:])
    out = RECEIPTS / "source-matched-four-arm"
    sources = json.loads((out / "arm-sources.json").read_text())
    fetch = sources["master_fetch_utc"]
    bundle.mkdir()
    for sub in ("base-source", "source-lock", "patches"):
        (bundle / sub).mkdir()
    copy(prior / "build-input/base-source", bundle / "base-source",
         ("master-source.json", "master-inventory.json.gz", "master-overlay.tar.gz"))
    copy(prior / "build-input", bundle,
         ("stage_master_remote.py", "make_campaign_config_v2.py"))
    copy(prior / "both-packed-stack-drivers", bundle, (
        "arm_exec.py", "bse_inputs.py", "devset-v1.json", "endpoint-cases.json",
        "paired_campaign.py", "profile_one.py", "prototype_pairs.py", "ps-owner-split-campaign.py",
        "ps1-campaign.py", "registered-cohort.json", "both-packed-stack-campaign.py", "verify_build.py",
    ))
    copy(prior / "add12-check-drivers-v4", bundle, (
        "d10-qualification.json.gz", "packed-planner-campaign.py", "resident-ao-campaign.py",
        "qualify-production.py", "qualify-retained.py", "prepare-worker-fixture.py",
        "final-route-readback.py",
    ))
    copy(PILOT / "stream", bundle, ("dft_stream.py", "ks_execution_readback.py"))
    copy(Path(__file__).resolve().parent, bundle, ("source-matched.py", "run-source-matched.sh"))
    if digest(bundle / "dft_stream.py") != WORKER_SHA:
        raise ValueError("registered worker has changed")
    fixture = bundle / "prepare-worker-fixture.py"
    old_sha = "8619baf35b4386dce74acd89f28ba0fb04f68c9667f2a679d6ba8539c7a2b2de"
    content = fixture.read_text()
    if content.count(old_sha) != 1:
        raise ValueError("unexpected copy of the archived tune fixture helper")
    fixture.write_text(content.replace(old_sha, WORKER_SHA))

    prior_patch = prior / "add12-build-overlay/patches/add12-master.patch"
    master_lock = json.loads((prior / "add12-build-overlay/source-lock/add12-master.json").read_text())
    expected = sources["arms"]["M"]
    if any(master_lock[key] != expected[key] for key in ("revision", "tree")):
        raise ValueError("master overlay differs from the declaration")
    if digest(prior_patch) != master_lock["overlay_sha256"]:
        raise ValueError("master overlay checksum differs")
    shutil.copyfile(prior_patch, bundle / "prior-master.patch")
    master_lock["fetch_utc"] = fetch
    write(bundle / "source-lock/M.json", master_lock)
    generator = ROUND2 / "notebook-prep/make-variant-overlay.py"
    spec = spec_from_file_location("arm_overlay", generator)
    overlay = module_from_spec(spec)
    spec.loader.exec_module(overlay)
    for arm, tree in (("A", "retained-storage"), ("AC", "retained-xc"), ("ACB", "retained-f4")):
        original_args = sys.argv
        try:
            sys.argv = [str(generator), str(prior / tree), str(bundle / "source-lock/M.json"),
                        str(bundle), arm.lower(), fetch]
            overlay.main()
        finally:
            sys.argv = original_args
        for directory, extension in (("source-lock", "json"), ("patches", "patch")):
            src = bundle / directory / f"{arm.lower()}.{extension}"
            if arm != arm.lower() and src.name != f"{arm}.{extension}":
                src.rename(src.with_name(f"{arm}.{extension}"))
        lock = json.loads((bundle / "source-lock" / f"{arm}.json").read_text())
        if any(lock[key] != sources["arms"][arm][key] for key in ("revision", "tree")):
            raise ValueError(f"staged overlay differs from the {arm} PR tree")

    accepted = RECEIPTS / "packed-retained-modes"
    shutil.copyfile(accepted / "engagement/engagement.json.gz", bundle / "prior-engagement.json.gz")
    expected_worker = {}
    for level in (3, 5):
        source = accepted / "worker" / f"l{level}-readback.jsonl"
        rows = [json.loads(line) for line in source.read_text().splitlines()]
        expected_worker[str(level)] = [{key: row[key] for key in ("id", "engaged", "fock_builds")}
                                       for row in rows]
    worker_ids = [row["id"] for row in expected_worker["3"]]
    if len(worker_ids) != 4 or worker_ids != [row["id"] for row in expected_worker["5"]]:
        raise ValueError("the approved tune-smoke cohort differs by level")
    write(bundle / "worker-expected.json", expected_worker)

    previous = {
        "d10_attribution": previous_repeats(
            RECEIPTS / "resident-four-jet/attribution/PAIRS.tsv", None, "n"
        ),
        "addendum_8_both_f4": previous_repeats(
            RECEIPTS / "both-packed-stack/PAIRS.tsv", "both-f4", "repeats"
        ),
    }
    maximum = max(row["max_rounds"] for grid in previous.values() for row in grid.values())
    cohort = bundle / "registered-cohort.json"
    controls = json.loads(cohort.read_text())
    if {key: sum(row["role"] == key for row in controls) for key in ("fitted", "exact")} != {
        "fitted": 8, "exact": 13,
    }:
        raise ValueError("the registered cohort changed")
    declaration = dict(
        arms=sources["arms"], worker_sha256=WORKER_SHA, cohort_sha256=digest(cohort), controls=controls,
        worker_ids=worker_ids, prior_qualification_sha256=digest(bundle / "prior-engagement.json.gz"),
        levels=[3, 5], endpoint="plain, untraced, cold complete energy plus analytic force, THREADS=1",
        repeat_rule={
            "fitted": dict(minimum=3, maximum=maximum, arms=["M", "A", "AC", "ACB"],
                           adaptive_pairs=[["M", "A"], ["A", "AC"], ["AC", "ACB"], ["M", "ACB"]]),
            "exact": dict(minimum=3, maximum=maximum, arms=["M", "A"], adaptive_pairs=[["M", "A"]]),
            "rotation": "cyclic order shifted by the zero-based index within the role and level "
                        "plus the round index",
            "stopping": "at least three complete rounds, then stop when each declared contrast has "
                        "max - min strictly smaller than the absolute paired median, or at the round limit",
            "prior_receipt_maxima": previous,
        },
        decision_rules={
            "minimum_fitted_above_spread": 5,
            "A": "M minus A fitted saving is positive and resolved at L3 and L5, and M minus A "
                 "exact mean paired saving is at least minus its mean paired spread at each level",
            "C": "A minus AC fitted saving is positive and resolved at L3 and L5",
            "B": "AC minus ACB fitted saving is positive and resolved at L3 and L5, else park B",
            "stop": "if A or C fails, stop and report without a re-time",
            "whole_stack": "M against ACB, or AC if B parks, using A for the exact endpoint",
            "primary": "registered relative_per_bin projection",
            "relative_x_percent_margins": {"3": 14.156, "5": 14.630},
            "absolute": "sensitivity only; if three projection criteria disagree, use only the "
                        "approved tune-block stream check",
        },
        counter_source="native host selection readback, with no destination in untraced calls",
    )
    write(out / "declared-timing.json", declaration)
    shutil.copyfile(out / "declared-timing.json", bundle / "declared-timing.json")
    frozen_files = sorted(path for path in bundle.rglob("*") if path.is_file())
    with (bundle / "SHA256SUMS").open("x") as stream:
        for path in frozen_files:
            stream.write(f"{digest(path)}  {path.relative_to(bundle).as_posix()}\n")


if __name__ == "__main__":
    main()
