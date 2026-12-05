from hashlib import sha256, file_digest
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import gzip

revision = sys.argv[1]
root = Path(sys.argv[2])
template = Path("/tmp/gqc-goal1/stage")
base = template / "source.tar.gz"
master = root / "master.tar.gz"
with master.open("wb") as f:
    subprocess.run(["git","archive","--format=tar.gz",revision],stdout=f,check=True)

def archive_manifest(archive):
    out = {}
    for info in archive:
        path = Path(info.name)
        if any(x == ".env" or x.startswith(".env.") for x in path.parts):
            raise ValueError(f"excluded file name: {path}")
        if info.isfile():
            with archive.extractfile(info) as f:
                out[info.name] = [file_digest(f, "sha256").hexdigest(), bool(info.mode & 0o111)]
        elif not info.isdir():
            raise ValueError(f"unexpected archive member: {info.name}")
    return out
with tarfile.open(base) as archive:
    old = archive_manifest(archive)
with tarfile.open(master) as archive:
    new = archive_manifest(archive)
changed = {name for name, value in new.items() if old.get(name) != value}
removed = sorted(set(old)-set(new))
source = root/"identity-master"
source.mkdir(exist_ok=False)
with tarfile.open(master) as archive, tarfile.open(root/"master-overlay.tar.gz","w:gz") as delta:
    for info in archive:
        archive.extract(info,source,filter="data")
        if info.name in changed:
            with archive.extractfile(info) as f:
                delta.addfile(info, f)
with gzip.open(root/"master-inventory.json.gz","wt") as f:
    json.dump({"files":new, "removed":removed},f,separators=(",",":"))
spec = importlib.util.spec_from_file_location("build_id", source/"tools/generate_build_identity.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
identity = mod._source_identity(source,mod._inventory(source,source/"cmake/GenerativeQCSourceIdentity.json"))
def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()
contract = {
    "revision":revision,"tree":subprocess.check_output(["git","rev-parse",revision+"^{tree}"],text=True).strip(),
    "fetch_utc":sys.argv[3], "source_archive_sha256":digest(master),
    "native_source_identity":identity,"task_files":{"build_task.py":digest(template/"build_task.py")},
    "base_archive_sha256":digest(base),"overlay_sha256":digest(root/"master-overlay.tar.gz"),
    "inventory_sha256":digest(root/"master-inventory.json.gz"),"changed_files":len(changed),"removed_files":len(removed),
    "protocol":{"use":"Transition1x stage 2 round 1 phase A diagnostic; off-block / authorized tune only"}}
(root/"master-source.json").write_text(json.dumps(contract,indent=2)+"\n")
print(len(old),len(new),len(changed),len(removed),(root/"master-overlay.tar.gz").stat().st_size,identity)
