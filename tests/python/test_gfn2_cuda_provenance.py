import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "src/xtb/native"
MANIFEST = RUNTIME / "CUDA_SOURCE_PROVENANCE.json"


def test_gfn2_cuda_source_manifest_is_current_and_gfn2_only() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert manifest["upstream_commit"] == "3c21f50195389b093941eb5ed6f1143b8802f96e"
    assert manifest["cpu_snapshot_commit"] == "5a67cc59ace94c8296e873503b2ae1298e7c2861"
    sources = manifest["cuda_sources"]
    assert sources
    assert len(sources) == len(set(sources))
    assert set(sources) == {
        path.relative_to(RUNTIME).as_posix() for path in (RUNTIME / "src").rglob("*.cu")
    }
    assert manifest["files"]

    adapted = []
    for relpath, record in manifest["files"].items():
        path = RUNTIME / relpath
        assert path.is_file(), relpath
        content = path.read_bytes()
        if os.name == "nt":
            content = content.replace(b"\r\n", b"\n")
        digest = hashlib.sha256(content).hexdigest()
        assert digest == record["vendored_sha256"], relpath
        if record["adapted"]:
            adapted.append(relpath)

        lowered = relpath.lower()
        assert "model/gfn1" not in lowered
        assert "parameters/gfn1" not in lowered
        assert "gfn1_classical_corrections" not in lowered

    # Every imported unit changed ownership namespace/includes. Scientific
    # adaptations are recorded separately from this mechanical common cutover.
    assert adapted == list(manifest["files"])
    assert manifest["native_ownership"]["root"] == "src/xtb/native"
    assert "src/backends/cuda/gfn2_spin.cu" in manifest["adaptations"]


def test_gfn2_cuda_kernels_do_not_take_reference_parameters() -> None:
    import re

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    signature = re.compile(r"__global__\s+[^({;]+\((.*?)\)\s*\{", re.DOTALL)
    offenders = []
    for relpath in manifest["cuda_sources"]:
        source = (RUNTIME / relpath).read_text(encoding="utf-8")
        for match in signature.finditer(source):
            if "&" in match.group(1):
                offenders.append(relpath)
                break
    assert offenders == []
