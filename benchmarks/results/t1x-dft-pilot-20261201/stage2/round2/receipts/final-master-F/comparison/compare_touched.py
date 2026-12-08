"""Attribute F's changes on the reviewed A and C paths using first-parent patches."""
import csv
import gzip
from pathlib import Path
import re
import subprocess
import sys


F = "5f8269e5c630855e07bde02e06caedecb14d4ffb"
REVIEWED = {"A": ("a0db0526f", "78472ee77", "3b8432d65"),
            "C2": ("2d8e0b596", "69798d3c0", "524e423b6")}


def git(*args):
    return subprocess.check_output(("git", *args)).decode()


def paths(*args):
    return set(git("diff", "--name-only", "--no-renames", "-z", *args).rstrip("\0").split("\0")) - {""}


def main():
    dest = Path(sys.argv[1])
    with (dest / "touched-paths.tsv").open("w") as f:
        out = csv.writer(f, delimiter="\t", lineterminator="\n")
        out.writerow(("qualified_tree", "path", "F_diff", "qualified_to_merge_commits",
                      "post_merge_commits", "F_numstat"))
        for name, (base, qualified, merged) in REVIEWED.items():
            own = sorted(paths(base, qualified))
            before = paths(qualified, merged, "--", *own)
            after = paths(merged, F, "--", *own)
            changed = paths(qualified, F, "--", *own)
            diff = git("diff", "--stat", qualified, F, "--", *own)
            (dest / f"{name}-F.stat").write_text(diff)
            patch = git("diff", "--full-index", qualified, F, "--", *own)
            (dest / f"{name}-F.patch.gz").write_bytes(gzip.compress(patch.encode(), mtime=0))
            base_commits = git("log", "--reverse", "--first-parent", "--format=%h %s", f"{base}..{merged}").splitlines()
            base_shas = [row.split(" ", 1)[0] for row in base_commits]
            for path in own:
                stat = git("diff", "--numstat", qualified, F, "--", path).split("\t")[:2]
                within = []
                if path in before:
                    # Compare the reachable master branch to the local qualification base
                    # and report merge-own changes separately from the inherited base drift.
                    for row, sha in zip(base_commits, base_shas, strict=True):
                        if path in paths(sha + "^", sha, "--", path) and sha != git("rev-parse", "--short", merged).strip():
                            within.append(row)
                    if not within:
                        within.append(f"{merged} squash/tree comparison needs inspection")
                downstream = git("log", "--reverse", "--first-parent", "--format=%h %s", f"{merged}..{F}", "--", path).splitlines()
                out.writerow((name, path, "changed" if path in changed else "same",
                              " | ".join(within) or "-", " | ".join(downstream if path in after else ()) or "-",
                              "/".join(stat) or "-"))


if __name__ == "__main__":
    main()
