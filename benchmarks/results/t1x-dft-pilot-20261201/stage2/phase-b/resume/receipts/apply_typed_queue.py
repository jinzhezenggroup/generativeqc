"""Register the corrected combined and a P4 retry before the next build reads them."""
import json
from pathlib import Path
import shutil
import sys

driver, ready, receipts = map(Path, sys.argv[1:])
if (receipts / "build-export" / "started").exists() or (receipts / "build-combined").exists():
    raise SystemExit("active build queue already passed the safe edit point")
head_file = driver / "heads.tsv"
old_heads = head_file.read_text()
old = {line.split("\t")[0]: line for line in old_heads.splitlines()}
new = {line.split("\t")[0]: line for line in (ready / "heads.tsv").read_text().splitlines()}
old_lock = json.loads((driver / "source-lock.json").read_text())
new_lock = json.loads((ready / "source-lock.json").read_text())
assert old_lock["p4-three-center"]["revision"] == old["p4-three-center"].split("\t")[2]
assert len(old["combined"]) == len(new["combined"])
old_lock["combined"] = new_lock["combined"]
old_lock["p4-typed"] = new_lock["p4-three-center"]
append = new["p4-three-center"].replace("p4-three-center\t", "p4-typed\t", 1)
assert not (driver / "patches/p4-typed.patch").exists()
for source, target in (("combined", "combined"), ("p4-three-center", "p4-typed")):
    shutil.copyfile(ready / f"{source}.patch", driver / f"patches/{target}.patch")
(driver / "source-lock.json").write_text(json.dumps(old_lock, indent=2) + "\n")
# The controller holds an open descriptor positioned before the last row.
# Keep the preceding bytes and row length identical and append a new row.
assert old_heads.endswith(old["combined"] + "\n")
with head_file.open("r+b") as handle:
    handle.seek(len(old_heads.encode()) - len((old["combined"] + "\n").encode()))
    handle.write((new["combined"] + "\n" + append + "\n").encode())
print(head_file.read_text(), end="")
