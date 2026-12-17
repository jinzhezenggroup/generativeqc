"""Audit CUDA AOT capabilities and enforce source-matched default decisions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT)]

from tools.generate_build_identity import _inventory, _source_identity
from tools.generativeqc_validation.cuda_aot_evidence import (
    apply_card_comparison_evidence,
    apply_compile_evidence,
    apply_endpoint_evidence,
)
from tools.generativeqc_validation.cuda_aot_policy import (
    MANIFEST,
    capability_audit,
    check_defaults,
)

DECISIONS = ROOT / "manifests/maintenance/cuda_aot_default_decisions.json"
AUDIT_OUTPUT = ROOT / "build/reports/cuda_aot_capability_audit.json"
EVIDENCE = Path("manifests/maintenance/cuda_aot_capability_evidence.json")


def _audit_report(
    root: Path, source_identity: str, *, verify_compile_inputs: bool = False
) -> dict:
    """Render capability and evidence decisions, not a whole-tree source stamp."""
    report = capability_audit(root / MANIFEST)
    evidence_path = root / EVIDENCE
    if evidence_path.exists():
        evidence = json.loads(evidence_path.read_text())
        apply_compile_evidence(
            report, root, evidence, source_identity, verify_inputs=verify_compile_inputs
        )
        if "endpoint_smoke" in evidence:
            apply_endpoint_evidence(
                report, root, evidence["endpoint_smoke"], source_identity
            )
        if "same_binary_card_comparison" in evidence:
            apply_card_comparison_evidence(
                report, root, evidence["same_binary_card_comparison"], source_identity
            )
    return report


def main() -> int:
    """Validate capabilities and evidence; optionally write the generated report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write-audit",
        nargs="?",
        const=AUDIT_OUTPUT,
        type=Path,
        metavar="PATH",
        help="Write the generated report (default: build/reports/cuda_aot_capability_audit.json)",
    )
    parser.add_argument(
        "--verify-compile-inputs",
        action="store_true",
        help="Opt-in reproduction of historical compile inputs; never a required refactor fingerprint",
    )
    parser.add_argument(
        "--replay-archive",
        action="store_true",
        help="Require the original diagnostic bundles and verify every declared digest",
    )
    args = parser.parse_args()
    try:
        source_identity = _source_identity(
            ROOT, _inventory(ROOT, ROOT / "cmake/GenerativeQCSourceIdentity.json")
        )
        # The default decisions and their pinned baselines are public inputs.
        # Archived diagnostics cannot qualify a default. Require all three
        # bundles for replay, even if the local archive is incomplete.
        if args.replay_archive or args.verify_compile_inputs:
            if not (ROOT / EVIDENCE).is_file():
                raise ValueError("missing archive declaration")
            report = _audit_report(
                ROOT, source_identity, verify_compile_inputs=args.verify_compile_inputs
            )
            if (
                not {
                    "compile_evidence",
                    "endpoint_smoke_evidence",
                    "same_binary_card_comparison",
                }
                <= report.keys()
            ):
                raise ValueError("incomplete archive declaration")
        else:
            report = capability_audit(ROOT / MANIFEST)
            print("Historical diagnostic replay not requested")
        result = check_defaults(
            ROOT, json.loads(DECISIONS.read_text()), source_identity=source_identity
        )
        if args.write_audit is not None:
            args.write_audit.parent.mkdir(parents=True, exist_ok=True)
            args.write_audit.write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
    except (ValueError, TypeError, KeyError, OSError, OverflowError) as error:
        print(f"CUDA AOT policy rejected: {error}", file=sys.stderr)
        return 1
    print(
        f"CUDA AOT audit: {len(report['rows'])} consumer features, {len(report['routes'])} representative targets"
    )
    print("CUDA AOT default decisions: " + json.dumps(result, sort_keys=True))
    if smoke := report.get("endpoint_smoke_evidence"):
        failed = sum(
            phase["status"] == "failed-scientific-gate"
            for arms in smoke["results"].values()
            for arm in arms.values()
            for phase in arm["phases"].values()
        )
        print(
            f"CUDA AOT diagnostic endpoints: {smoke['source_status']}, {failed} failed arm/phase groups retained; not global-default qualification"
        )
    if comparison := report.get("same_binary_card_comparison"):
        secondary = comparison["secondary"]
        print(
            f"CUDA AOT same-binary card diagnostic: {secondary['device_name']}, {secondary['source_status']}; not cross-SM or performance qualification"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
