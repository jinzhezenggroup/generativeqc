"""Freeze the D10 flags after compact Vxc qualification."""

from hashlib import file_digest
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


if __name__ == "__main__":
    d9_path, profile_path, qualification, build_root, evidence, worker, output = map(Path, sys.argv[1:])
    base, summary = read(d9_path), read(profile_path)
    if not summary["complete"] or not summary["eligible_for_declaring"]:
        raise SystemExit("D10 requires the completed and eligible compact Vxc qualification")
    native = read(build_root / "snapshot-native-readback.json")
    config_sha, _ = (build_root / "compact-vxc-config.sha256").read_text().split(maxsplit=1)
    worker_sha = digest(worker)
    if worker_sha != base["worker_sha256"]:
        raise SystemExit("D10 worker differs from the registered D9 worker")
    flags = {
        **base["flags"],
        "GENERATIVEQC_DIAG_KS_DF_RESIDENT_AO": "1",
        "GENERATIVEQC_DIAG_KS_DF_COMPACT_VXC_GEMM": "1",
    }
    declaration = {
        "revision": native["revision"], "build_sha256": native["sha256"],
        "native_source_identity": native["native_identity"], "cfg_sha256": config_sha,
        "qualification_sha256": digest(qualification),
        "profile_qualification_sha256": digest(profile_path),
        "archive_evidence_sha256": digest(evidence), "worker_sha256": worker_sha,
        "accepted": ["scf8192", "force_match", "resident_ao", "compact_vxc"],
        "control_levels": sum(row["fitted"] + row["exact"] for row in summary["levels"].values()),
        "baseline_flags": {}, "flags": flags,
        "comparison": "Automatic vs D9 + R1 + compact indexed FP64 Vxc",
        "r1_usage": "Qualifies the bounded refusal only. Stays at zero resident bytes.",
        "target": "Same registered projections and margins as D9.",
        "accepted_tiles": base["accepted_tiles"],
        "exclusions": base["exclusions"],
    }
    with output.open("x") as handle:
        handle.write(json.dumps(declaration, indent=2) + "\n")
