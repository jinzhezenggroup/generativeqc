"""Add the corrected Track 0 draft to the remaining local build queue."""
import json
from pathlib import Path
import shutil
import sys

driver, ready, receipts = map(Path, sys.argv[1:])
if (receipts / "build-p4-typed").exists() or (receipts / "build.finished").exists():
    raise SystemExit("active build queue already passed the safe append point")
path = driver / "source-lock.json"
source_lock = json.loads(path.read_text())
assert "p4-typed" in source_lock and "export-fixed" not in source_lock
data = json.loads((ready / "source-lock.json").read_text())
shutil.copyfile(ready / "export-fixed.patch", driver / "patches/export-fixed.patch")
source_lock["export-fixed"] = data
path.write_text(json.dumps(source_lock, indent=2) + "\n")
with (driver / "heads.tsv").open("a") as queue:
    queue.write(f"export-fixed\tfeat/cuda-ks-result-fock-work\t{data['revision']}\n")
print((driver / "heads.tsv").read_text(), end="")
