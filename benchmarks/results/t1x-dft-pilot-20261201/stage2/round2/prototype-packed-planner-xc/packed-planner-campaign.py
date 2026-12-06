"""Addendum 9 eligibility and cold E+F comparisons on the registered controls."""

from __future__ import annotations

from collections import Counter
import hashlib
import importlib
import json
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
stack = importlib.import_module("both-packed-stack-campaign")

NPRIME = "GENERATIVEQC_DIAG_DF_AUTOMATIC_PACKED"
F4 = stack.SWITCHES["f4"]
F5 = {
    "f5a": {"GENERATIVEQC_CUDA_KS_AO_DISCOVERY": "device"},
    **{key: {stack.SWITCHES[key]: "1"} for key in stack.F5},
}
TILES = {
    "scf8192": {"GENERATIVEQC_DIAG_KS_DF_SCF_TILE_8192": "1"},
    "force_match": {"GENERATIVEQC_DIAG_KS_DF_MATCH_FORCE_TILE": "1"},
}
ITEMS = {**F5, **TILES}
BASE = {NPRIME: "1", F4: "1"}
AO_OBSERVE = {"S2R2_COLLECT_AO_DIAGNOSTIC": "1"}
TILE_ORDER = (4096, 1024)


def options(names):
    return {k: v for name in names for k, v in ITEMS[name].items()}


def bit_equal(left, right):
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def history_delta(before, after):
    """Keep separate envelopes for each physical history field on one control."""
    fields = {}

    def visit(a, b, field):
        if type(a) is not type(b):
            raise ValueError(f"SCF history type changed at {field}")
        if isinstance(a, list):
            for left, right in zip(a, b, strict=True):
                visit(left, right, field)
        elif isinstance(a, dict):
            if a.keys() != b.keys():
                raise ValueError(f"SCF history keys changed at {field}")
            for key in a:
                visit(a[key], b[key], f"{field}.{key}" if field else key)
        elif isinstance(a, float):
            fields[field] = max(fields.get(field, 0.0), abs(a - b))
        elif a != b:
            raise ValueError(f"discrete SCF history changed at {field}")

    visit(before, after, "")
    return fields


def f5_df_row(before, after, floor):
    delta = stack.compare(after, before)
    energy = bit_equal(before["energy"], after["energy"])
    history = before["ks_history"] is not None and bit_equal(
        before["ks_history"], after["ks_history"]
    )
    return dict(
        energy_bit_equal=energy, history_bit_equal=history,
        delta=delta, off_vs_off_force_max=floor["max_force"], off_repeats=floor["n"],
        within_repeat_floor=delta["force_component_abs"] <= floor["max_force"],
        accepted=energy and history and delta["force_component_abs"] <= floor["max_force"],
    )


def signature(observed):
    # Exclude observed free-space snapshots and timings. These are the resolved
    # owner layout, mapping, decisions, materialization and force providers.
    return {
        "owners": [(q["operator"], q["value_storage"], q["quote"]["value_source_mapping"],
                    q["quote"]["retained_occupied_rank"]) for q in observed["owners"]],
        "metric": observed["metric"],
        "materializations": observed["materializations"],
        "refusals": observed["refusals"],
        "force_operations": observed["force_operations"],
        "force_radial_slots": [r["long_range"] for r in observed["force_routes"]],
        "exact_lr_replay_regions": observed["exact_lr_replay_regions"],
        "spectral_tile": observed["spectral"].get("response_spectral_executed_tile", 0),
    }


def observed_tiles(row, directory):
    forces = []
    for path in directory.glob("trace-*.jsonl"):
        with path.open() as trace:
            for line in trace:
                op = json.loads(line)
                if op["operation"] == "stationary_force":
                    if not op["valid"] or op["dropped_regions"]:
                        raise ValueError("invalid stationary force trace")
                    forces.append(op["counters"]["grid_tile_points"])
    (force,) = forces
    return row["tile_points"], force


class Campaign(stack.Campaign):
    def __init__(self, project, config, root, revision, evidence_path):
        super().__init__(project, config, root, revision)
        cfg = stack.read(config)
        switches = {*BASE, *options(ITEMS), *AO_OBSERVE}
        if any(switches & env.keys() for env in (cfg["environment"], cfg["arm_environment"]["gqc"])):
            raise ValueError("ambient diagnostic options in the pinned build config")
        self.revision = revision
        self.archive_evidence_sha256 = hashlib.sha256(evidence_path.read_bytes()).hexdigest()
        old = stack.read(evidence_path)
        self.old_tiles = {(row["level"], row["id"]): row for row in old["tiles"]}
        self.floor = {(row["level"], row["id"]): row for row in old["floor"]}
        expected = {(level, row["id"]) for level in stack.LEVELS for row in self.cases}
        if set(self.old_tiles) != expected or set(self.floor) != expected:
            raise ValueError("archive evidence does not cover exactly the registered controls")

    def observe(self, case, level, label, switches, oracle, packed=True):
        row, path = self.run(case, level, label, switches, trace=True)
        view = stack.evidence(path, {**row, "switches": stack.BOTH if packed else {}}, case["role"])
        view.update(
            endpoint=stack.split.pair_record(row, oracle, self.caps(level, "df"), case["role"]),
            xc_tiles=observed_tiles(row, path), ao_selection=row["ao_selection"],
        )
        if view["issues"]:
            raise ValueError(f"{label}: {view['issues']}")
        return row, view

    def compare_work(self, before, after, level, kind="df"):
        stack.assert_work(before, after)
        if any(before[key] != after[key] for key in ("grid_points", "executed_backend")):
            raise ValueError("grid size or executed backend changed")
        delta = stack.compare(after, before)
        if any(delta[k] > cap for k, cap in self.caps(level, kind).items()):
            raise ValueError(f"candidate-to-incumbent comparison exceeds frozen caps: {delta}")
        return delta

    def tile_expected(self, names, role):
        if role == "exact":
            return TILE_ORDER
        scf = 8192 if "scf8192" in names else TILE_ORDER[0]
        return scf, scf if "force_match" in names else TILE_ORDER[1]

    def direct_qualification(self):
        rows = []
        direct = [c for c in self.cases if c["id"].endswith(("rxn5941:1941", "rxn5941:9"))]
        if len(direct) != 2:
            raise ValueError("missing Direct tune controls")
        for level in stack.LEVELS:
            for case in direct:
                tag = f"direct-L{level}-{case['id'].rsplit(':', 1)[1]}"
                oracle = self.oracle(case, level, tag + "-oracle", direct=True)
                a, b = [
                    self.run(case, level, f"{tag}-off-{n}", AO_OBSERVE,
                             mode="gqc-direct", trace=True)[0] for n in (1, 2)
                ]
                floor = self.compare_work(a, b, level, "direct")
                floor_history = history_delta(a["ks_history"], b["ks_history"])
                for trial in (a, b):
                    stack.split.pair_record(trial, oracle, self.caps(level, "direct"), a["route"])
                for name in ("f5a", "f5b", "f5c_core"):
                    result = dict(id=case["id"], level=level, item=name, floor=floor,
                                  history_floor=floor_history, scf_xc_tile=a["tile_points"])
                    extra = {**F5[name], **AO_OBSERVE}
                    if name == "f5b":
                        extra[stack.VERIFY_GROUPS] = "1"
                    try:
                        on, path = self.run(case, level, f"{tag}-{name}", extra,
                                            mode="gqc-direct", trace=True)
                        stack.split.pair_record(on, oracle, self.caps(level, "direct"), a["route"])
                        delta = self.compare_work(a, on, level, "direct")
                        history = history_delta(a["ks_history"], on["ks_history"])
                        engaged = self.f5_engaged(name, on, path, a)
                        off_bits = {k: bit_equal(a[k], b[k]) for k in ("energy", "ks_history")}
                        bits = {k: bit_equal(a[k], on[k]) for k in ("energy", "ks_history")}
                        within = all(delta[k] <= x for k, x in floor.items()) and all(
                            history[key] <= floor_history[key] for key in history
                        )
                        result.update(engaged=engaged, off_bits=off_bits, candidate_bits=bits,
                                      candidate=delta, history_candidate=history,
                                      accepted=bool(engaged) and within and
                                      (not all(off_bits.values()) or all(bits.values())))
                    except (ValueError, RuntimeError) as error:
                        result.update(accepted=False, error=str(error))
                    rows.append(result)
                    stack.write(self.root / "direct-qualification.json", rows)
        return {
            key: all(row["accepted"] for row in rows if row["item"] == key)
            for key in ("f5a", "f5b", "f5c_core")
        }

    def f5_engaged(self, name, row, path, before, view=None):
        if name == "f5a":
            # Device discovery returns the completed map rather than per-point jets.
            # 'selected' alone describes AO selection, not its discovery backend.
            old, new = before["ao_selection"], row["ao_selection"]
            return bool(old and new and old["selected"] == new["selected"] == 1 and
                        new["discovery_d2h_bytes"] < old["discovery_d2h_bytes"])
        if view is not None:
            return bool(view["switch_hits"][name])
        return any(
            r["event"] == "VALUE" and r.get("key") == {
                "f5b": "diagnostic_device_group_points",
                "f5c_core": "diagnostic_core_guess_deferred",
            }[name] and r["value"] > 0
            for src in path.glob("progress-*.jsonl")
            for r in map(json.loads, src.read_text().splitlines())
        )

    def qualify(self):
        direct = self.direct_qualification()
        fitted_hits, rejected, f5_rows = Counter(), {}, []
        frozen = {}
        for level in stack.LEVELS:
            for index, case in enumerate(self.cases):
                tag = f"L{level}-{index:02d}"
                key = (level, case["id"])
                oracle = self.oracle(case, level, tag + "-oracle")
                auto, auto_view = self.observe(case, level, tag + "-automatic", {}, oracle, packed=False)
                forced, forced_view = self.observe(
                    case, level, tag + "-forced-both-f4", {**stack.BOTH, F4: "1"}, oracle,
                )
                base, view = self.observe(case, level, tag + "-nprime-f4",
                                          {**BASE, **AO_OBSERVE}, oracle)
                self.compare_work(auto, base, level)
                self.compare_work(forced, base, level)
                old = self.old_tiles[key]
                if (view["xc_tiles"] != (old["tile_points"], old["force_tile_points"]) or
                    signature(view) != signature(forced_view) or
                    not all(q["quote"].get("diagnostic_compact_ks_packed") == 1
                            for q in view["owners"])):
                    raise ValueError(f"{tag}: N′ disagreed with forced both+F4")
                if case["role"] == "fitted":
                    tile = view["spectral"]["response_spectral_executed_tile"]
                    if tile != min(512, view["metric"][1]["naux"]) or not view["erf_shell_launches"]:
                        raise ValueError(f"{tag}: F4 capacity-driven spectral panels did not execute")
                frozen[level, index] = (oracle, auto, base, view)
                views = {"automatic": auto_view, "forced": forced_view, "nprime-f4": view}
                for name in ITEMS:
                    label = f"{tag}-{name}"
                    switches = {**BASE, **ITEMS[name], **AO_OBSERVE}
                    if name == "f5b":
                        switches[stack.VERIFY_GROUPS] = "1"
                    try:
                        row, check = self.observe(case, level, label, switches, oracle)
                        self.compare_work(base, row, level)
                        if signature(check) != signature(view):
                            raise ValueError("unrelated DF plan selection changed")
                        if name in F5:
                            measured = f5_df_row(base, row, self.floor[key])
                            engaged = self.f5_engaged(name, row, self.root / label, base, check)
                            measured.update(id=case["id"], level=level, item=name, role=case["role"],
                                            engaged=engaged, oracle=check["endpoint"]["delta"],
                                            work_unchanged=True)
                            f5_rows.append(measured)
                            check["f5_criterion"] = measured
                            if not measured["accepted"]:
                                rejected.setdefault(name, []).append(f"{tag}: F5 repeat floor or bit test")
                        else:
                            expected = self.tile_expected((name,), case["role"])
                            if check["xc_tiles"] != expected:
                                raise ValueError(f"executed XC tiles {check['xc_tiles']} differ from {expected}")
                            if (row["ao_selection"]["requested"], row["ao_selection"]["selected"]) != (
                                base["ao_selection"]["requested"], base["ao_selection"]["selected"]
                            ):
                                raise ValueError("AO discovery selection changed")
                            engaged = check["xc_tiles"] != view["xc_tiles"]
                        check["engaged"] = engaged
                        fitted_hits[name] += bool(engaged) and case["role"] == "fitted"
                        views[name] = check
                    except (ValueError, RuntimeError) as error:
                        if name in F5:
                            f5_rows.append(dict(id=case["id"], level=level, item=name, role=case["role"],
                                                accepted=False, error=str(error)))
                        rejected.setdefault(name, []).append(f"{tag}: {error}")
                        views[name] = {"error": str(error)}
                stack.write(self.root / (tag + "-engagement.json"), dict(case, level=level, arms=views))
                stack.write(self.root / "f5-force-floor.json", f5_rows)

        passing = [name for name in ITEMS if fitted_hits[name] == 16 and name not in rejected
                   and direct.get(name, True)]
        # Verify the exact configuration that will be declared. SCF/force
        # reordering has the cap gate; a surviving F5 set separately retains
        # the energy/history and same-control force checks at the chosen tiles.
        if len(passing) >= 2:
            tile_only = [name for name in passing if name in TILES]
            f5_only = [name for name in passing if name in F5]
            for (level, index), (oracle, auto, base, view) in frozen.items():
                tag = f"L{level}-{index:02d}"
                case = self.cases[index]
                combo, observed = self.observe(
                    case, level, tag + "-combined-preflight", {**BASE, **options(passing)}, oracle,
                )
                self.compare_work(auto, combo, level)
                if signature(observed) != signature(view) or observed["xc_tiles"] != self.tile_expected(
                    passing, case["role"]
                ):
                    raise ValueError(f"{tag}: combined preflight changed an unrelated route or tile")
                if f5_only:
                    without = base
                    if tile_only:
                        without, _ = self.observe(
                            case, level, tag + "-without-f5-preflight",
                            {**BASE, **options(tile_only)}, oracle,
                        )
                    response = f5_df_row(without, combo, self.floor[level, case["id"]])
                    if not response["accepted"]:
                        raise ValueError(f"{tag}: combined F5 numerical acceptance failed: {response}")
                stack.write(self.root / (tag + "-combined-preflight.json"), observed)

        result = dict(revision=self.revision, cfg_sha256=self.config_sha,
                      archive_evidence_sha256=self.archive_evidence_sha256,
                      accepted=passing, rejected=rejected, fitted_engagement=fitted_hits,
                      direct=direct, flags={**BASE, **options(passing)}, controls=42)
        stack.write(self.root / "qualification.json", result)

    def pairs(self, stage, declaration_path):
        declaration = stack.read(declaration_path)
        if declaration["revision"] != self.revision or declaration["cfg_sha256"] != self.config_sha:
            raise ValueError("deciding declaration does not match this binary/configuration")
        active = declaration["accepted"]
        if not set(active).issubset(ITEMS) or declaration["flags"] != {**BASE, **options(active)}:
            raise ValueError("deciding arm differs from the declared switches")
        mapping = {
            "decision": ("declared", {}, declaration["flags"]),
            "tile-increment": ("tile-increment", BASE, {**BASE, **options(k for k in active if k in TILES)}),
            "f5-increment": ("f5-increment", BASE, {**BASE, **options(k for k in active if k in F5)}),
            "dense-f4": ("dense-f4", {}, {F4: "1"}),
        }
        arm, before, after = mapping[stage]
        if before == after:
            raise ValueError("no accepted switches for this optional increment")
        stack.write(self.root / "comparisons.json", {arm: [before, after]})
        summary = {arm: []}
        for level in stack.LEVELS:
            caps = self.caps(level, "df")
            for index, case in enumerate(self.cases):
                if stage == "dense-f4" and case["role"] != "fitted":
                    continue
                tag = f"L{level}-{index:02d}"
                oracle = self.oracle(case, level, tag + "-oracle")
                if stage == "dense-f4":
                    base, base_view = self.observe(
                        case, level, tag + "-dense-f4-off-trace", before, oracle, packed=False,
                    )
                    trial, trace = self.observe(
                        case, level, tag + "-dense-f4-on-trace", after, oracle, packed=False,
                    )
                    self.compare_work(base, trial, level)
                    tiles = [v["spectral"]["response_spectral_executed_tile"] for v in (base_view, trace)]
                    if tiles != [64, min(512, trace["metric"][1]["naux"])]:
                        raise ValueError(f"{tag}: dense erf F4 did not engage: {tiles}")
                    stack.write(self.root / (tag + "-dense-f4-engagement.json"),
                                dict(id=case["id"], level=level, tiles=tiles,
                                     off=base_view, on=trace))
                group = (("incumbent", before), ("candidate", after))
                pairs = []
                for repeat in range(7):
                    raw, pair = {}, {}
                    for side, switches in group[::(-1 if (repeat + index) % 2 else 1)]:
                        raw[side], _ = self.run(case, level, f"{tag}-{arm}-r{repeat}-{side}", switches)
                        pair[side] = stack.split.pair_record(raw[side], oracle, caps, case["role"])
                    pair["candidate"]["delta_against_incumbent"] = self.compare_work(
                        raw["incumbent"], raw["candidate"], level,
                    )
                    if stage == "f5-increment":
                        checks = f5_df_row(raw["incumbent"], raw["candidate"], self.floor[level, case["id"]])
                        if not checks["accepted"]:
                            raise ValueError(f"{tag}: plain F5 increment failed the repeat floor: {checks}")
                    pairs.append(pair)
                    changes = [p["incumbent"]["seconds"] - p["candidate"]["seconds"] for p in pairs]
                    if len(pairs) >= 3 and max(changes) - min(changes) < abs(median(changes)):
                        break
                summary[arm].append(stack.split.summarized(case, level, pairs))
                stack.write(self.root / "summary.json", summary)


def main():
    project, config, work = map(Path, sys.argv[1:4])
    revision, stage = sys.argv[4:6]
    campaign = Campaign(project, config, work, revision, Path(sys.argv[6]))
    with campaign.commands:
        if stage == "engagement":
            campaign.qualify()
        else:
            campaign.pairs(stage, Path(sys.argv[7]))


if __name__ == "__main__":
    main()
