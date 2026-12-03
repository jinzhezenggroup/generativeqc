"""Authenticate staged bytes and extract the exact GenerativeQC source archive (run on the qz CPU notebook)."""
import hashlib, json, tarfile
from pathlib import Path
ROOT = Path(__file__).resolve().parent
c = json.loads((ROOT / "source.json").read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
for name, expected in c["files"].items():
    if sha(ROOT / name) != expected:
        raise ValueError("staged file differs: " + name)
for target in ("source", "staged.json", "claim", "task-receipt.json"):
    if (ROOT / target).exists():
        raise FileExistsError("preserve staged attempt: " + target)
def safe_extract(archive, dest):
    with tarfile.open(archive) as t:
        for m in t.getmembers():
            parts = Path(m.name).parts
            if m.name.startswith("/") or ".." in parts or any(p.startswith("._") or p == ".env" or p.startswith(".env.") for p in parts):
                raise ValueError("unsafe member " + m.name)
        t.extractall(dest, filter="data")
(ROOT / "source").mkdir()
safe_extract(ROOT / "source.tar.gz", ROOT / "source")
import importlib.util
spec = importlib.util.spec_from_file_location("ident", ROOT / "source/tools/generate_build_identity.py")
ident = importlib.util.module_from_spec(spec); spec.loader.exec_module(ident)
native = ident._source_identity(ROOT / "source", ident._inventory(ROOT / "source", ROOT / "source/cmake/GenerativeQCSourceIdentity.json"))
(ROOT / "staged.json").write_text(json.dumps({"status": "HOST_STAGED_NO_GPU_EXECUTION", "native_source_identity": native, "source": c}, indent=2) + "\n")
print("HOST_STAGED", c["revision"], native)
