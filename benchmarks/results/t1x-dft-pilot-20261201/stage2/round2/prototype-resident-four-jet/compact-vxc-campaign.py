"""Qualify the existing indexed FP64 potential owner on compact fitted calls."""

import importlib
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parent))
r1 = importlib.import_module("resident-ao-campaign")
d9, stack = r1.d9, r1.stack
SWITCH = "GENERATIVEQC_DIAG_KS_DF_COMPACT_VXC_GEMM"


def potential_profile(path):
    reductions = []
    for event in r1.records(path, "trace"):
        if event["operation"] != "cuda_ks_xc_shared":
            continue
        spans = [region for region in event["regions"] if region["name"] == "xc_potential"]
        if not spans or any(region["gpu_ms"] is None for region in spans):
            raise ValueError("missing bounded potential spans")
        reductions.append({
            "potential_gpu_elapsed_ms": sum(region["gpu_ms"] for region in spans),
            "potential_host_ms": sum(region["host_ms"] for region in spans),
            "potential_tiles": len(spans),
        })
    return reductions


class Campaign(r1.Campaign):
    def __init__(self, project, config, root, revision, archive_path):
        super().__init__(project, config, root, revision, archive_path)
        cfg = stack.read(config)
        if any(SWITCH in env for env in (cfg["environment"], cfg["arm_environment"]["gqc"])):
            raise ValueError("ambient compact Vxc switch in the build receipt")

    def qualify(self):
        results = []
        settings = {**r1.FLAGS, r1.SWITCH: "1"}
        for level in stack.LEVELS:
            for index, case in enumerate(self.cases):
                tag = f"L{level}-{index:02d}"
                oracle = self.oracle(case, level, f"{tag}-oracle")
                off, before, xc_before, r1_before = self.observe_resident(
                    case, level, f"{tag}-off", settings, oracle)
                on, after, xc_after, r1_after = self.observe_resident(
                    case, level, f"{tag}-on", {**settings, SWITCH: "1"}, oracle)
                delta = self.compare_work(off, on, level)
                if (d9.signature(before) != d9.signature(after)
                        or before["xc_tiles"] != after["xc_tiles"]
                        or r1.ao_plan(before) != r1.ao_plan(after)
                        or off["jk_action_counts"] != on["jk_action_counts"]):
                    raise ValueError(f"{tag}: another DF/XC selection changed")
                if any(r1_before.get(k) != r1_after.get(k) for k in (
                    "point_batch_tiles", "resident_ao_bytes", "exact_replayed",
                )):
                    raise ValueError(f"{tag}: R1 selection changed")
                allowance = "xc_potential_provider_allowance"
                fitted = case["role"] == "fitted"
                for a, b in zip(xc_before, xc_after, strict=True):
                    if (any(a[k] != b[k] for k in a if k != allowance)
                            or a[allowance] or (b[allowance] and not fitted)):
                        raise ValueError(f"{tag}: potential provider changed on the wrong path")
                if len({x[allowance] for x in xc_after}) != 1:
                    raise ValueError(f"{tag}: potential binding changed across builds")
                plan = {r["key"]: r["value"] for r in
                        r1.records(self.root / f"{tag}-on", "progress")
                        if r["name"] == "diagnostic_ks_df_compact_vxc" and r["event"] == "VALUE"}
                if bool(plan) != fitted:
                    raise ValueError(f"{tag}: compact potential admission on the wrong path")
                if plan and (
                    plan["provider_allowance_bytes"] != xc_after[0][allowance]
                    or plan["matrix_bytes"] + plan["provider_allowance_bytes"] > plan["budget_bytes"]
                    or plan["budget_bytes"] > 128 << 20
                    or (bool(plan["provider_allowance_bytes"]) !=
                        (plan["algorithm"] == "indexed-symmetric-cross-gemm"))
                ):
                    raise ValueError(f"{tag}: potential route or capacity quote is inconsistent")
                profile_a = potential_profile(self.root / f"{tag}-off")
                profile_b = potential_profile(self.root / f"{tag}-on")
                if [r["potential_tiles"] for r in profile_a] != [
                    r["potential_tiles"] for r in profile_b
                ]:
                    raise ValueError(f"{tag}: potential tiling changed")
                results.append({
                    "id": case["id"], "bin": case["bin"], "role": case["role"],
                    "level": level, "grid_points": on["grid_points"],
                    "iterations": on["iterations"], "fock_builds": on["fock_builds"],
                    "tile": after["xc_tiles"], "planner": d9.signature(after),
                    "delta_against_switch_off": delta,
                    "oracle_off": before["endpoint"], "oracle_on": after["endpoint"],
                    "energy_bit_equal": d9.bit_equal(off["energy"], on["energy"]),
                    "history_bit_equal": d9.bit_equal(off["ks_history"], on["ks_history"]),
                    "provider_plan": plan,
                    "peak_device_bytes": [before["peak_sampled_device_bytes"],
                                          after["peak_sampled_device_bytes"]],
                    "resident_ao_bytes": xc_after[0]["xc_resident_ao_bytes"],
                    "potential_profile": {"off": profile_a, "on": profile_b},
                })
                stack.write(self.root / "qualification.json", results)


if __name__ == "__main__":
    project, config, output = map(Path, sys.argv[1:4])
    revision, archive = sys.argv[4:]
    controller = Campaign(project, config, output, revision, Path(archive))
    with controller.commands:
        controller.qualify()
