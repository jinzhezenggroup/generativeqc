from hashlib import file_digest
from pathlib import Path
import gzip
import json
import shutil
import sys
import tarfile

p, baseline, b = map(Path, sys.argv[1:])
contract = json.loads((p/"master-source.json").read_text())
assert b.name == "build-"+contract["revision"][:7]
def digest(file):
    with file.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()
def valid_name(name):
    path = Path(name)
    assert not path.is_absolute() and ".." not in path.parts
    assert all(not item.startswith(".env") for item in path.parts)
    return path
source = b/"source"
source.mkdir(parents=True)
original = baseline/"source.tar.gz"
assert digest(original) == contract["base_archive_sha256"]
for file, key in [(p/"master-overlay.tar.gz","overlay_sha256"), (p/"master-inventory.json.gz","inventory_sha256")]:
    assert digest(file) == contract[key]
with gzip.open(p/"master-inventory.json.gz","rt") as f:
    inventory = json.load(f)
def extract(archive):
    with tarfile.open(archive) as t:
        for x in t:
            valid_name(x.name)
            assert x.isfile() or x.isdir(), x
            t.extract(x,source,filter="data")
extract(original)
for path in inventory["removed"]:
    (source / valid_name(path)).unlink()
extract(p/"master-overlay.tar.gz")
seen = set()
for path in source.rglob("*"):
    if path.is_file():
        name = path.relative_to(source).as_posix()
        seen.add(name)
        assert [digest(path),bool(path.stat().st_mode & 0o111)] == inventory["files"][name], name
assert seen == set(inventory["files"]), sorted(set(inventory["files"])-seen)
for name, expected in contract["task_files"].items():
    shutil.copyfile(baseline/name,b/name)
    assert digest(b/name) == expected
shutil.copyfile(p/"master-source.json",b/"source.json")
print("VERIFIED MASTER", contract["revision"], len(seen), contract["native_source_identity"], flush=True)
