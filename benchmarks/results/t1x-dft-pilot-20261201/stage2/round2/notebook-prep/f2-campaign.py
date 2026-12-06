"""Verify dense factor preparation at matched density, then pair F2 endpoints."""

from __future__ import annotations

import json
import math
from pathlib import Path
import os
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paired_campaign as campaign

DENSE_PACK = {"GENERATIVEQC_DIAG_DF_DENSE_PACKED_SOURCE": "1"}
LEASE = {"GENERATIVEQC_DIAG_DF_TRUNCATED_RAW": "1"}
TRACE = "resident_dense_packed_source"


def factor(path):
    with path.open("rb") as handle:
        n, a = map(int, np.fromfile(handle, dtype="<u8", count=2))
    if path.stat().st_size != 16 + 8 * n * n * a:
        raise ValueError(f"factor extent differs from its receipt: {path}")
    return np.memmap(path, dtype="<f8", mode="r", offset=16, shape=(n, n, a))


def matched_density_factors(before, after, density):
    if before.shape != after.shape or density.shape != before.shape[:2]:
        raise ValueError("matched-density factor comparison has incompatible dimensions")
    j, k = np.zeros(2), np.zeros(2)
    maximum, asymmetry = 0., 0.
    for start in range(0, before.shape[2], 16):
        left = np.ascontiguousarray(np.moveaxis(before[:, :, start:start + 16], -1, 0))
        right = np.ascontiguousarray(np.moveaxis(after[:, :, start:start + 16], -1, 0))
        if not (np.isfinite(left).all() and np.isfinite(right).all()):
            raise ValueError("nonfinite whitened three-centre factor")
        maximum = max(maximum, float(np.max(abs(left - right))))
        asymmetry = max(asymmetry, float(np.max(abs(right - right.swapaxes(1, 2)))))
        for arm, block in enumerate((left, right)):
            charge = np.einsum("ij,pij->p", density, block)
            j[arm] += 0.5 * np.dot(charge, charge)
            db = density @ block
            k[arm] -= 0.25 * np.einsum("pij,pji->", db, db)
    return dict(nbf=before.shape[0], naux=before.shape[2], factor_max_abs=maximum,
                candidate_pair_asymmetry=asymmetry, coulomb_eh=j.tolist(),
                exchange_eh=k.tolist(), coulomb_delta_eh=float(abs(j[1] - j[0])),
                exchange_delta_eh=float(abs(k[1] - k[0])))


def run_case(project, config, root, row, level, flags, density=None, mode="gqc"):
    argv = [
        sys.executable, "-I", "-B", str(HERE / "arm_exec.py"), str(config), "gqc",
        str(root.with_suffix(".cache")), str(HERE / "f2-factor-probe.py"),
        str(project), str(project / "work-wb97x-589b5c1"), str(root), mode,
        row["stream"], str(level), row["id"], "trace",
    ]
    env = {
        name: value for name, value in os.environ.items()
        if not name.startswith(("GENERATIVEQC_DIAG_", "GENERATIVEQC_DF_TRACE",
                                "GENERATIVEQC_DF_PROGRESS_TRACE", "GENERATIVEQC_DF_HOST_TRACE"))
    }
    env.update(THREADS="1", **flags)
    if density is not None:
        env["S2R2_DF_FIXED_DENSITY"] = str(density)
    campaign.write(root.with_suffix(".command.json"), dict(argv=argv, flags=flags,
                                                          export_density=density is not None))
    with root.with_suffix(".log").open("x") as log:
        subprocess.run(argv, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    return campaign.read(root / "results.jsonl"), campaign.trace_digest(root)


def validate_pair(row, level, before, after, caps):
    errors = campaign.compare(after, before)
    if (any(errors[k] > caps[k] for k in caps)
            or any(before[k] != after[k] for k in ("iterations", "fock_builds", "converged"))
            or after["converged"] is not True):
        raise ValueError(f"F2 physical parity failed for {row['id']} L{level}: {errors}")
    return errors


def packed_layouts(root):
    layouts = []
    for path in root.glob("trace-*.jsonl"):
        for line in path.read_text().splitlines():
            counters = json.loads(line).get("counters", {})
            if not (pairs := counters.get(f"{TRACE}_pairs")):
                continue
            capacity = counters[f"{TRACE}_pair_capacity"]
            panels = counters[f"{TRACE}_panels"]
            layouts.append(dict(pairs=pairs, capacity=capacity, panels=panels, tail=pairs % capacity,
                                partial_row_boundaries=[
                                    boundary for boundary in range(capacity, pairs, capacity)
                                    if math.isqrt(8 * boundary + 1) ** 2 != 8 * boundary + 1
                                ]))
            if panels != (pairs + capacity - 1) // capacity:
                raise ValueError("lower-pair materialization omitted a panel")
    return layouts


def verify(project, config, work, rows):
    work.mkdir()
    receipts = []
    controls = rows
    for level in (3, 5):
        caps = campaign.read(project / f"work-wb97x-589b5c1/stream/caps-measure-wb97x-l{level}-589b5c1.json")["caps"]["df"]
        for i, row in enumerate(controls):
            root = work / f"L{level}-{i}"
            root.mkdir()
            density = root / "incumbent-density.npy"
            arms = {}
            for label, flags in (("dense", {}), ("lower", DENSE_PACK)):
                args = {**flags, "GENERATIVEQC_DIAG_F2_DUMP_PREFIX": str(root / label)}
                arms[label] = run_case(project, config, root / label, row, level, args,
                                       density if label == "dense" else None)
            incumbent, prior = arms["dense"]
            candidate, observed = arms["lower"]
            counts = observed["counters"]
            channels = {}
            artifacts = []
            for radial in ("full", "erf"):
                left, right = (root / f"{arm}.{radial}.bin" for arm in ("dense", "lower"))
                if radial == "erf" and row["role"] == "exact":
                    artifacts.extend(path for path in (left, right) if path.exists())
                    continue
                channels[radial] = matched_density_factors(factor(left), factor(right), np.load(density))
                artifacts.extend((left, right))
            layouts = packed_layouts(root / "lower")
            # Absolute bound for the change in J + c_full*K_full + c_erf*K_erf.
            # Both physical mixing coefficients have magnitude at most one.
            # On an exact control only the fitted full-range terms change.
            forward_bound = (channels["full"]["coulomb_delta_eh"]
                             + channels["full"]["exchange_delta_eh"]
                             + channels.get("erf", {}).get("exchange_delta_eh", 0.))
            receipt = dict(id=row["id"], level=level, role=row["role"], factors=channels,
                           layouts=layouts,
                           fixed_density_forward_difference_bound_eh=forward_bound,
                           incumbent=prior, candidate=observed,
                           endpoint_delta=campaign.compare(candidate, incumbent))
            receipts.append(receipt)
            campaign.write(work / "factor-parity.json", receipts)
            if not counts.get(f"{TRACE}_panels") or prior["counters"].get(f"{TRACE}_panels"):
                raise ValueError(f"F2 packed source was not observed for {row['id']} L{level}")
            if row["id"].endswith("5941:9") and not counts.get("resident_whitening_factor_gemms"):
                raise ValueError(f"F2 full-rank whitening was not observed on frame 9 L{level}")
            validate_pair(row, level, incumbent, candidate, caps)
            for radial, check in channels.items():
                if check["candidate_pair_asymmetry"] != 0:
                    raise ValueError(f"F2 {radial} fixed-density parity failed for {row['id']} L{level}: {check}")
            # Factor dumps live in /tmp. Keep only the sidecars and reductions.
            for path in artifacts:
                path.unlink()
        frame = next(row for row in controls if row["id"].endswith("5941:9"))
        _, trace = run_case(project, config, work / f"L{level}-combined", frame, level,
                            {**DENSE_PACK, **LEASE})
        counts = trace["counters"]
        campaign.write(work / f"L{level}-combined.json", trace)
        ordinary = next(row for row in receipts if row["id"] == frame["id"] and row["level"] == level)
        if not any(row["partial_row_boundaries"] and row["tail"] for row in ordinary["layouts"]):
            raise ValueError(f"F2 did not exercise a partial AO row and a tail on frame 9 at L{level}")
        if (not counts.get(f"{TRACE}_panels")
                or not counts.get("response_spectral_raw_lease_slices")
                or counts.get("response_spectral_packed_raw_panels")
                or counts.get("resident_truncated_raw_bytes") != counts.get("response_spectral_raw_lease_bytes")):
            raise ValueError(f"F1 and F2 did not share their raw source fill at L{level}")


def main():
    project, config, work = map(Path, sys.argv[1:])
    work.mkdir()
    registered = campaign.cohort(project)
    verify(project, config, work / "engagement", registered)
    configs = work / "configs.json"
    campaign.write(configs, {"base": str(config), "f2-build": str(config)})
    campaign.PAIR_CHECK = validate_pair
    for stage, switches in (("f2-alone", DENSE_PACK), ("f1-f2", {**DENSE_PACK, **LEASE})):
        campaign.BENCHMARKS[stage] = ("f2-build", "df", (stage,))
        campaign.pairing.ISOLATED_KNOBS[stage] = switches
        sys.argv = [sys.argv[0], "--project", str(project), "--configs", str(configs),
                    "--out", str(work / stage), "--step", stage]
        campaign.main()


if __name__ == "__main__":
    main()
