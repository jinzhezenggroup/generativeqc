"""Qualify the packed DF stack on the registered 21 controls."""

from __future__ import annotations

from collections import Counter
import hashlib
import importlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paired_campaign import cohort, compare, read, write

split = importlib.import_module("ps-owner-split-campaign")
BOTH = {split.SELECTOR: "both"}
SWITCHES = {
    "f3": "GENERATIVEQC_DIAG_DF_BATCHED_SPECTRAL_W",
    "f4": "GENERATIVEQC_DIAG_DF_CAPACITY_SPECTRAL_TILE",
    "f5b": "GENERATIVEQC_DIAG_KS_DEVICE_GRID_GROUPS",
    "f5c_core": "GENERATIVEQC_DIAG_KS_LAZY_CORE_GUESS",
    "f5c_integrals": "GENERATIVEQC_DIAG_KS_REUSE_ONE_ELECTRON",
}
VERIFY_GROUPS = "GENERATIVEQC_DIAG_KS_VERIFY_GRID_GROUPS"
SQUEEZE = "GENERATIVEQC_DIAG_DF_SPECTRAL_RETRY_COLUMNS"
F5 = ("f5b", "f5c_core", "f5c_integrals")
LEVELS = (3, 5)
WORK = ("route", "iterations", "fock_builds", "converged")
CAP_FILES = {
    "gates-measure-wb97x-l3-589b5c1.json": "929bd003006f423329af6867fc9c2ab904b5916371cae29f504f057fd8f16e96",
    "caps-measure-wb97x-l3-589b5c1.json": "4e9c79f1f61c730e3dc83be51bc0c4a786eb5de750e2034b7100faf6a9df1bbd",
    "gates-measure-wb97x-l5-589b5c1.json": "41a633f8977fbac500789476b390dbea64ed266e911c8757cdf2decb5a27297d",
    "caps-measure-wb97x-l5-589b5c1.json": "25eb21cde18b2d108132bb845d9128eee4aa1a9a81350c50f18601b098fc0dde",
}


def flags(names, *, packed=True, verify=False):
    settings = dict(BOTH) if packed else {}
    settings.update({SWITCHES[name]: "1" for name in names})
    if verify and "f5b" in names:
        settings[VERIFY_GROUPS] = "1"
    return settings


def assert_work(before, after):
    if any(before[key] != after[key] for key in WORK) or type(after["fock_builds"]) is not int:
        raise ValueError(f"physical work changed: {[(k, before[k], after[k]) for k in WORK]}")


def assert_bits(before, after):
    assert_work(before, after)
    for key in ("energy", "forces", "ks_history"):
        if before[key] is None or json.dumps(before[key], sort_keys=True) != json.dumps(
            after[key], sort_keys=True
        ):
            raise ValueError(f"bit identity failed for {key}: {compare(after, before)}")


def evidence(path, record, role):
    packed = record["switches"].get(split.SELECTOR) == "both"
    trace = split.inspect("both" if packed else "automatic", record, path, role)
    counters, progress = Counter(), Counter()
    for source in sorted(path.glob("trace-*.jsonl")):
        for line in source.read_text().splitlines():
            event = json.loads(line)
            if event.get("operation") == "force_response":
                counters.update(event.get("counters", {}))
    for source in sorted(path.glob("progress-*.jsonl")):
        for line in source.read_text().splitlines():
            event = json.loads(line)
            if (
                event["event"] == "VALUE"
                and event["name"].startswith("diagnostic_")
                and type(event["value"]) is int
            ):
                progress[event["key"]] += int(event["value"])
    trace["erf_shell_launches"] = {
        key.removeprefix("spectral_erf_shell_launch_"): count
        for key, count in counters.items()
        if key.startswith("spectral_erf_shell_launch_")
    }
    trace["spectral"] = {
        key: value for key, value in counters.items()
        if key.startswith("response_spectral_") or key == "response_ledger_panel_replans"
    }
    trace["switch_hits"] = {
        "f3": counters["response_spectral_batched_weight_blocks"],
        "f4": counters["response_spectral_executed_tile"],
        "f5b": progress["diagnostic_device_group_points"],
        "f5c_core": progress["diagnostic_core_guess_deferred"],
        "f5c_integrals": progress["diagnostic_one_electron_reused"],
    }
    return trace


class Campaign:
    def __init__(self, project, config, root, revision):
        self.project, self.config, self.root = project, config, root
        self.cases = cohort(project)
        prior_cohort = read(HERE / "registered-cohort.json")
        if self.cases != prior_cohort or Counter(case["role"] for case in self.cases) != {
            "fitted": 8, "exact": 13,
        }:
            raise ValueError("control inventory differs from the per-owner split")
        configuration = read(config)
        ablations = set(SWITCHES.values()) | set(BOTH) | {
            split.TILE, split.ps1.STORAGE, VERIFY_GROUPS, SQUEEZE,
        }
        if configuration["source_revision"] != revision or any(
            ablations.intersection(env)
            for env in (configuration["environment"], configuration["arm_environment"]["gqc"])
        ):
            raise ValueError("stack requires the pinned binary and a clean configuration")
        self.config_sha = hashlib.sha256(config.read_bytes()).hexdigest()
        self.frozen = project / "work-wb97x-589b5c1"
        for filename, expected in CAP_FILES.items():
            path = self.frozen / "stream" / filename
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"frozen acceptance hash mismatch: {path}")
        self.root.mkdir()
        self.commands = (root / "commands.jsonl").open("x", buffering=1)
        self.ambient = {
            k: v for k, v in os.environ.items()
            if not k.startswith(("GENERATIVEQC_", "PYSCF_", "GPU4PYSCF_", "CUPY_", "S2R2_"))
        }
        self.ambient.update(THREADS="1")
        write(root / "cohort.json", self.cases)

    def caps(self, level, kind):
        return read(self.frozen / f"stream/caps-measure-wb97x-l{level}-589b5c1.json")["caps"][kind]

    def run(self, case, level, name, options, *, mode="gqc", trace=False):
        path = self.root / name
        engine = "gqc" if mode.startswith("gqc") else "gpu4pyscf"
        cache = path.with_suffix(".cache") if engine == "gqc" else self.root / "oracle.cache"
        command = [
            sys.executable, "-I", "-B", str(HERE / "arm_exec.py"), str(self.config), engine,
            str(cache), str(HERE / "profile_one.py"), str(self.project), str(self.frozen),
            str(path), mode, case["stream"], str(level), case["id"], "trace" if trace else "plain",
        ]
        print(json.dumps(dict(
            name=name, command=command, config_sha256=self.config_sha, switches=options,
        )), file=self.commands)
        monitor = None
        memory = path.with_suffix(".memory-mib")
        with path.with_suffix(".log").open("x") as log:
            try:
                if trace:
                    with memory.open("x") as samples:
                        monitor = subprocess.Popen(
                            ["nvidia-smi", "--query-gpu=memory.used",
                             "--format=csv,noheader,nounits", "-lms", "100"],
                            stdout=samples, stderr=subprocess.DEVNULL,
                        )
                status = subprocess.run(
                    command, stdout=log, stderr=subprocess.STDOUT,
                    env={**self.ambient, **options}, check=False,
                )
            finally:
                if monitor is not None:
                    monitor.terminate()
                    monitor.wait()
        print(json.dumps(dict(name=name, exit=status.returncode)), file=self.commands)
        if status.returncode:
            result = path / "results.jsonl"
            message = read(result) if result.exists() else {}
            raise RuntimeError(
                f"{name} exited {status.returncode}; command {command!r}; "
                f"{message.get('error_type', '')} {message.get('error', '')}; "
                f"see {path.with_suffix('.log')}"
            )
        row = read(path / "results.jsonl")
        row["switches"] = options
        if trace:
            peaks = [int(line) for line in memory.read_text().splitlines() if line.strip().isdigit()]
            row["peak_sampled_device_bytes"] = max(peaks) << 20 if peaks else None
        return row, path

    def oracle(self, case, level, name, direct=False):
        mode = "g4p-direct" if direct else "mixed" if case["role"] == "exact" else "g4p"
        row, _ = self.run(case, level, name, {}, mode=mode)
        if row["converged"] is not True or not all(
            value is True for key, value in row["gates"].items() if key.startswith("G")
        ):
            raise ValueError(f"independent oracle failed frozen acceptance for {case['id']} L{level}")
        return row

    def inspect(self, case, level, name, options, oracle, baseline=None, same_bits=False):
        record, path = self.run(case, level, name, options, trace=True)
        observed = evidence(path, record, case["role"])
        observed["endpoint"] = split.pair_record(
            record, oracle, self.caps(level, "df"), case["role"]
        )
        if observed["issues"]:
            raise ValueError(f"{name}: {observed['issues']}")
        if baseline is not None:
            before, before_trace = baseline
            assert_work(before, record)
            if [tuple(owner[key] for key in ("rank", "full_rank", "response_valid"))
                for owner in before_trace["metric"]] != [
                tuple(owner[key] for key in ("rank", "full_rank", "response_valid"))
                for owner in observed["metric"]
            ]:
                raise ValueError(f"{name} changed the rank or the response decision")
            observed["delta_against_base"] = compare(record, before)
            caps = self.caps(level, "df")
            if any(observed["delta_against_base"][key] > cap for key, cap in caps.items()):
                raise ValueError(f"{name} differs from the incumbent beyond the frozen caps")
            if same_bits:
                assert_bits(before, record)
        return record, observed

    def engagement(self):
        hits = {name: Counter() for name in SWITCHES}
        rejected = {}
        base = {}
        direct_checks = []
        for level in LEVELS:
            for index, case in enumerate(self.cases):
                tag = f"L{level}-{index:02d}"
                oracle = self.oracle(case, level, f"{tag}-oracle")
                auto = self.inspect(case, level, f"{tag}-automatic", {}, oracle)
                both = self.inspect(case, level, f"{tag}-both", BOTH, oracle, auto)
                base[(level, index)] = (both, oracle)
                arms = {"automatic": auto[1], "both": both[1]}
                for name in SWITCHES:
                    try:
                        _, observed = self.inspect(
                            case, level, f"{tag}-{name}", flags((name,), verify=True),
                            oracle, both, same_bits=name in F5,
                        )
                        arms[name] = observed
                        engaged = observed["switch_hits"][name]
                        if name == "f4":
                            engaged = engaged > both[1]["switch_hits"][name]
                        if engaged:
                            hits[name][level] += 1
                    except (ValueError, RuntimeError) as error:
                        rejected.setdefault(name, []).append(f"{tag}: {error}")
                        arms[name] = {"failure": str(error)}
                write(self.root / f"{tag}-engagement.json", dict(case, level=level, arms=arms))

        direct = [case for case in self.cases if case["id"].endswith(("rxn5941:1941", "rxn5941:9"))]
        if len(direct) != 2:
            raise ValueError("missing registered Direct bit-identity fixtures")
        for level in LEVELS:
            for case in direct:
                tag = f"direct-L{level}-{case['id'].split(':')[-1]}"
                oracle = self.oracle(case, level, f"{tag}-oracle", direct=True)
                before, _ = self.run(case, level, f"{tag}-base", {}, mode="gqc-direct", trace=True)
                caps = self.caps(level, "direct")
                split.pair_record(before, oracle, caps, before["route"])
                for name in ("f5b", "f5c_core"):
                    try:
                        after, path = self.run(
                            case, level, f"{tag}-{name}", flags((name,), packed=False, verify=True),
                            mode="gqc-direct", trace=True,
                        )
                        assert_bits(before, after)
                        value = split.pair_record(after, oracle, caps, before["route"])
                        trace = split.ps1.trace_digest(path)
                        direct_checks.append(dict(tag=tag, item=name, endpoint=value,
                                                  markers=trace["progress_values"], bit_equal=True))
                    except (ValueError, RuntimeError) as error:
                        rejected.setdefault(name, []).append(f"{tag}: {error}")
                        direct_checks.append(dict(tag=tag, item=name, bit_equal=False, error=str(error)))
                write(self.root / "direct-bit-identity.json", direct_checks)

        active = [name for name in SWITCHES if all(hits[name][level] for level in LEVELS)
                  and name not in rejected]
        write(self.root / "qualification.json", dict(engagement=hits, rejected=rejected, active=active))
        if "f4" in active:
            index, case = next((i, c) for i, c in enumerate(self.cases)
                               if c["id"].endswith("rxn5941:9"))
            both, oracle = base[(3, index)]
            _, squeezed = self.inspect(
                case, 3, "f4-bounded-retry", {**flags(("f4",)), SQUEEZE: "160"}, oracle, both,
            )
            numbers = squeezed["spectral"]
            if not numbers["response_ledger_panel_replans"] or not (
                numbers["response_spectral_executed_tile"] <= 160
                < numbers["response_spectral_requested_tile"]
            ):
                raise ValueError("bounded F4 tile retry did not engage")
            write(self.root / "f4-bounded-retry.json", squeezed)

        self.qualify_stack(active, base)

    def qualify_stack(self, active, base):
        preserve_bits = bool(set(active).intersection(F5))
        for (level, index), (both, oracle) in base.items():
            tag = f"L{level}-{index:02d}"
            case = self.cases[index]
            no_f5 = tuple(name for name in active if name not in F5)
            if not preserve_bits:
                earlier = both
            else:
                earlier = self.inspect(
                    case, level, f"{tag}-all-without-f5", flags(no_f5), oracle, both,
                )
            _, observed = self.inspect(
                case, level, f"{tag}-all-on", flags(active, verify=True), oracle, earlier,
                same_bits=preserve_bits,
            )
            write(self.root / f"{tag}-all-on.json", dict(case, level=level, **observed))

    def resume_stack_engagement(self, prior):
        # Retain every completed individual qualification and its oracle.
        # Continue after the combined preflight used the F5 bit gate even
        # though every F5 switch had already been excluded.
        active = read(prior / "qualification.json")["active"]
        prior_cohort = read(prior / "cohort.json")
        if self.cases != prior_cohort or set(active).intersection(F5):
            raise ValueError("resume needs the pinned cohort and a stack without F5")
        base = {}
        for level in LEVELS:
            for index, case in enumerate(self.cases):
                tag = f"L{level}-{index:02d}"
                observed = read(prior / f"{tag}-engagement.json")
                if observed["id"] != case["id"] or observed["coord_sha256"] != case["coord_sha256"]:
                    raise ValueError("resume engagement differs from the registered geometry")
                both = read(prior / f"{tag}-both/results.jsonl")
                oracle = read(prior / f"{tag}-oracle/results.jsonl")
                base[level, index] = ((both, observed["arms"]["both"]), oracle)
        self.qualify_stack(active, base)

    def profile(self):
        (case,) = [case for case in self.cases if case["id"].endswith("rxn5941:9")]
        for level in LEVELS:
            row, _ = self.run(case, level, f"L{level}-both-profile", BOTH, trace=True)
            write(self.root / f"L{level}-profile-summary.json", row)

    def pairs(self, qualification):
        active = read(qualification)["active"]
        f5 = tuple(name for name in F5 if name in active)
        comparisons = {
            "both": ({}, BOTH),
            **({"both-f3": (BOTH, flags(("f3",)))} if "f3" in active else {}),
            **({"both-f4": (BOTH, flags(("f4",)))} if "f4" in active else {}),
            **({"both-f5": (BOTH, flags(f5))} if f5 else {}),
            "all-on": ({}, flags(active)),
        }
        write(self.root / "comparisons.json", comparisons)
        summary = {arm: [] for arm in comparisons}
        for level in LEVELS:
            caps = self.caps(level, "df")
            arms = list(comparisons)
            for index, case in enumerate(self.cases):
                tag = f"L{level}-{index:02d}"
                oracle = self.oracle(case, level, f"{tag}-oracle")
                shift = index % len(arms)
                for arm in arms[shift:] + arms[:shift]:
                    before, after = comparisons[arm]
                    group = (("incumbent", before), ("candidate", after))
                    pairs = []
                    for repeat in range(7):
                        raw, pair = {}, {}
                        for side, options in group[::(-1 if (repeat + index) % 2 else 1)]:
                            name = f"{tag}-{arm}-r{repeat}-{side}"
                            raw[side], _ = self.run(case, level, name, options)
                            pair[side] = split.pair_record(raw[side], oracle, caps, case["role"])
                        assert_work(raw["incumbent"], raw["candidate"])
                        delta = compare(raw["candidate"], raw["incumbent"])
                        if any(delta[key] > cap for key, cap in caps.items()):
                            raise ValueError(f"paired endpoints differ beyond the cap: {tag} {arm} {delta}")
                        pl = pair["candidate"]
                        pl["delta_against_incumbent"] = delta
                        if arm == "both-f5":
                            assert_bits(raw["incumbent"], raw["candidate"])
                        pairs.append(pair)
                        changes = [p["incumbent"]["seconds"] - p["candidate"]["seconds"] for p in pairs]
                        if len(pairs) >= 3 and max(changes) - min(changes) < abs(median(changes)):
                            break
                    summary[arm].append(split.summarized(case, level, pairs))
                    write(self.root / "summary.json", summary)


def main():
    project, config, output = map(Path, sys.argv[1:4])
    revision, stage = sys.argv[4:6]
    controller = Campaign(project, config, output, revision)
    with controller.commands:
        if stage == "engagement":
            controller.engagement()
        elif stage == "resume-stack-engagement":
            controller.resume_stack_engagement(Path(sys.argv[6]))
        elif stage == "profile":
            controller.profile()
        elif stage == "pairs":
            controller.pairs(Path(sys.argv[6]))
        else:
            raise ValueError(f"unknown stack stage: {stage}")


if __name__ == "__main__":
    main()
