"""Verify the fresh common base and the union of the scoped qualification refs."""

from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def paths(before, after):
    return set(git("diff", "--name-only", before, after).splitlines())


def blob(revision, path):
    return git("ls-tree", revision, "--", path)


def main():
    out, fetch_utc, master = sys.argv[1:]
    original = {key: git("rev-parse", revision) for key, revision in
                (("A", "8f743c212"), ("B", "37730db0a"), ("C", "ce9552e17"))}
    refs = {
        "M": master,
        "A": "perf/cuda-compact-range-df-storage-rebased",
        "AC": "perf/cuda-compact-range-df-xc-rebased",
        "ACB": "perf/cuda-compact-erf-force-panels-rebased",
    }
    arms = {name: dict(ref=ref, revision=git("rev-parse", ref),
                      tree=git("rev-parse", ref + "^{tree}")) for name, ref in refs.items()}
    rev = {name: item["revision"] for name, item in arms.items()}
    prior = git("rev-parse", "a0db0526f")
    if rev["M"] != prior:
        raise ValueError("the fresh master differs from the reviewed common base")
    if git("merge-base", rev["A"], original["A"]) != original["A"]:
        raise ValueError("A does not retain the accepted A changes")
    for child, parent in (("AC", rev["A"]), ("ACB", rev["AC"])):
        if git("rev-parse", rev[child] + "^") != parent:
            raise ValueError(f"unexpected arm parent for {child}")
    if git("merge-base", rev["M"], rev["A"]) != rev["M"]:
        raise ValueError("A does not descend from fresh master")
    for label, alias in (("AC", "diag/s2r2-source-matched-ac-final"),
                         ("ACB", "diag/s2r2-source-matched-acb-final")):
        if git("rev-parse", alias) != rev[label]:
            raise ValueError(f"{alias} does not designate the corresponding PR tree")

    owners = defaultdict(list)
    tips = {"A": rev["A"], "C": original["C"], "B": original["B"]}
    for label, base in (("A", prior), ("C", prior), ("B", original["A"])):
        for filename in paths(base, tips[label]):
            owners[filename].append(label)
    if paths(prior, rev["ACB"]) != set(owners):
        raise ValueError("ACB has a path outside the declared union or a missing change")
    if paths(prior, rev["AC"]) != {p for p, labels in owners.items() if labels != ["B"]}:
        raise ValueError("AC differs from the A and C path union")
    allowed_overlaps = {
        "src/dft/compact_range_df_policy.hpp",
        "src/dft/cuda_ks.cpp",
        "src/methods/dft_method.cpp",
        "src/dft/cuda_stationary_controller.cpp",
        "src/dft/cuda_stationary_controller.hpp",
        "python/generativeqc/ks_diagnostics.py",
        "src/dft/ks_execution_selection.hpp",
        "tests/python/test_lr_df_admission_failures.py",
    }
    inherited = {
        "src/scf/fock_prepared.cpp": "B",
        "src/scf/fock_prepared.hpp": "B",
    }
    unchanged, overlaps = {}, {}
    for filename, labels in sorted(owners.items()):
        inputs = {label: blob(tips[label], filename) for label in labels}
        expected = set(inputs.values())
        if len(expected) == 1:
            if blob(rev["ACB"], filename) not in expected:
                raise ValueError(f"ACB modified a unique or identical change: {filename}")
            if labels != ["B"] and blob(rev["AC"], filename) not in expected:
                raise ValueError(f"AC modified a unique or identical change: {filename}")
            unchanged[filename] = labels
        elif filename in inherited:
            if blob(rev["ACB"], filename) != inputs[inherited[filename]]:
                raise ValueError(f"the inherited B blob changed: {filename}")
            unchanged[filename] = labels
        elif filename in allowed_overlaps:
            overlaps[filename] = {"inputs": inputs, "ac": blob(rev["AC"], filename),
                                  "acb": blob(rev["ACB"], filename)}
        else:
            raise ValueError(f"unexpected inter-arm overlap: {filename}")
    pr_deltas = {label: {"parent": rev[parent], "head": rev[child],
                         "paths": sorted(paths(rev[parent], rev[child]))}
                 for label, parent, child in (("A", "M", "A"), ("C", "A", "AC"), ("B", "AC", "ACB"))}
    superseded = {arm: git("rev-parse", earlier) for arm, earlier in (
        ("A", "aff2c253b"), ("AC", "63468fd70"), ("ACB", "3e8eda893"),
    )}
    for arm, before in superseded.items():
        for filename in paths(before, rev[arm]):
            old = git("show", f"{before}:{filename}")
            new = git("show", f"{rev[arm]}:{filename}")
            if old.split() != new.split():
                raise ValueError(f"post-declaration change is not formatting: {arm}: {filename}")
    receipt = {
        "master_fetch_utc": fetch_utc, "addendum_13": original, "arms": arms,
        "superseded_before_timing": superseded,
        "pr_parent_diffs": pr_deltas,
        "upstream_touched_path_changes": [], "exact_blob_matches": unchanged,
        "overlapping_paths": overlaps,
    }
    Path(out).write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
