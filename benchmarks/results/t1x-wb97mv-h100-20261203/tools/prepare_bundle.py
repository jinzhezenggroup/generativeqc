"""Build the local Transition1x publication from selected, already-completed results."""
import argparse
import hashlib
import json
import lzma
import math
import os
from pathlib import Path
import re
import shutil

MAX_BYTES = 1 << 20
XZ = 9 | lzma.PRESET_EXTREME
SETS = ("gpu_diag", "build", "shared_disk_io")
ANALYSIS = ("stream_analyze", "engine_agreement", "dataset_hours", "startup_analyze", "memory_peaks")
TOOLS = {
    "stream": (*[f"{name}.py" for name in ANALYSIS], "compare_runs.py", "route_classify.py",
               "fallback_accounting.py", "diag_window_check.py", "diag_window_check_posthoc.py",
               "g4p_rounds.py", "g4p_window_sensitivity.py", "l5_route_coverage.py",
               "run_streams.py", "dft_stream.py", "bse_inputs.py", "freeze_thresholds.py"),
    "remote": ("run_measure_analysis_v2.sh", "run_h100_route_replay.sh",
               "run_h100_measure_v2.sh", "freeze_v2.sh"),
}
STAGE = "prep-replay-20261203/postmeasure"
CAMPAIGN = "t1x-dft-pilot-20261201"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def plain(value, *, compact=False):
    kwargs = {"separators": (",", ":")} if compact else {"indent": 2}
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, **kwargs) + "\n").encode()


def parse(path):
    data = path.read_bytes()
    return json.loads(lzma.decompress(data) if path.suffix == ".xz" else data)


RATIO_SET_NAMES = {
    "gpu_diag": "gpu_diag",
    "build": "build",
    "shared_disk_io": "shared_disk_io",
    "gpu_diag_or_build": "gpu_diag_build_union",
}
RATIO_KEYS = {
    f"gqc-{arm}_over_gpu4pyscf-{arm}__{metric}": arm
    for arm in ("df", "direct") for metric in ("throughput", "dataset_gpu_hours")
}


def summary_estimate(estimate, key):
    counts = estimate["streams_per_bin"]
    if len(counts) != 6 or any(type(n) is not int or n < 0 for n in counts):
        raise ValueError("expected six original nonnegative stream counts")
    sparse = [f"{i + 1} ({n})" for i, n in enumerate(counts) if n < 2]
    point = estimate["ratios"].get(key, {})
    value, interval = point.get("value"), point.get("ci95")
    reason = None
    if sparse:
        reason = "Fewer than 2 remaining streams in bin(s): " + ", ".join(sparse) + "."
    elif (estimate["bootstrap"]["replicates"] < 1
          or not isinstance(interval, list) or len(interval) != 2
          or not all(isinstance(n, (int, float)) and math.isfinite(n) for n in (value, *interval))):
        reason = estimate.get("unavailable_reason", "Bootstrap did not produce a finite 95% interval.")
    return {"value": None if reason else value, "ci95": None if reason else interval,
            "estimable": reason is None, "reason": reason}


def sensitivity_summary(sensitivity, frozen):
    if set(frozen) != RATIO_KEYS.keys() or sensitivity["all_configurations"]["ratios"] != frozen:
        raise ValueError("ratio sensitivity baseline differs from stream_analyze")
    summary = {}
    for key, arm in RATIO_KEYS.items():
        baseline = frozen[key]["value"]
        if not math.isfinite(baseline) or baseline <= 0:
            raise ValueError(f"{key}: expected a positive finite baseline ratio")
        excluded, attributed = {}, {}
        for name, source in RATIO_SET_NAMES.items():
            entry = sensitivity["sets"][source]
            b, c = entry["paired_exclusion"], entry["gpu4pyscf_attribution"]
            excluded[name] = {**summary_estimate(b, key),
                              "streams_remaining_per_bin": b["streams_per_bin"]}
            attributed[name] = {**summary_estimate(c, key), "contrast_used": {
                arm: c["reference_factors"][f"gpu4pyscf-{arm}"]["factor"]
            }}
        candidates = [(f"{method}:{name}", item["value"])
                      for method, cases in (("b", excluded), ("c", attributed))
                      for name, item in cases.items() if item["estimable"]]
        low_from, low = min([("a", baseline), *candidates], key=lambda row: row[1])
        large_from, large = max(((name, abs(value / baseline - 1)) for name, value in candidates),
                                key=lambda row: row[1])
        summary[key] = {
            "a_all_configurations": {
                "value": baseline, "ci95": frozen[key]["ci95"],
                "source": f"stream_analyze.json.xz:dataset_estimate.ratios.{key}",
            },
            "b_excluding_in_window": excluded, "c_attribution_g4p_only": attributed,
            "minimum": {"value": low, "from": low_from},
            "max_relative_change_from_a": {"value": large, "from": large_from},
        }
    return summary


class Bundle:
    def __init__(self, pilot, qz, output):
        self.pilot, self.qz, self.output = pilot, qz, output
        config = parse(qz / "build-bb066df/campaign-config-g4p-latest.json")
        self.qz_root = str(Path(config["source"]).parent.parent)
        if not self.qz_root.startswith("/inspire/") or not self.qz_root.endswith("dft-t1x-20261201"):
            raise ValueError("expected a pinned campaign root in the qz configuration")
        self.originals = []
        self.records = []
        self.summary = {}
        self.values = {}

    def write(self, name, data, *, records=False):
        if len(data) > MAX_BYTES:
            raise ValueError(f"{name}: {len(data)} bytes exceeds 1 MiB")
        path = self.output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            handle.write(data)
        row = {"path": name, "bytes": len(data), "sha256": sha(data)}
        if records:
            self.records.append(row)
        return row

    def relative_text(self, text):
        def replace(match):
            relative = os.path.relpath(match[0], self.qz_root)
            return "${R}" if relative == "." else "${R}/" + relative
        return re.sub(r"/inspire/[^{}\s'\"`(),:;\]\\]+", replace, text)

    def source(self, path):
        return ("${R}/" + path.relative_to(self.qz).as_posix() if path.is_relative_to(self.qz)
                else "${PILOT}/" + path.relative_to(self.pilot).as_posix())

    def relocate(self, path, data, name):
        text = data.decode()
        if name.startswith("tools/remote/"):
            text = text.replace("R=${R:-" + self.qz_root + "}",
                                'R=${R:?Set R to the absolute qz campaign root}')
        updated = self.relative_text(text).encode()
        if updated != data:
            stored = path.read_bytes()
            item = {"source_file": self.source(path), "output_file": name, "sha256": sha(stored),
                    "bytes": len(stored)}
            self.originals.append(item)
            print(f'{item["sha256"]}  {item["source_file"]} -> {name}', flush=True)
        return updated

    def analysis(self, source, name, *, updates=None):
        raw = source.read_bytes()
        data = self.relocate(source, raw, name)
        value = json.loads(data)
        if updates:
            value.update(json.loads(self.relative_text(plain(updates, compact=True).decode())))
            data = plain(value, compact=True)
        self.write(name, lzma.compress(data, preset=XZ))
        self.values[name] = value

    def fragment(self, path, name):
        return json.loads(self.relocate(path, path.read_bytes(), name))

    def text(self, path, name):
        data = self.relocate(path, path.read_bytes(), name)
        self.write(name, data)

    def checked_input(self, path, expected):
        data = path.read_bytes()
        if (len(data), sha(data)) != (expected["bytes"], expected["sha256"]):
            raise ValueError(f"{path}: source record identity mismatch")
        return data

    def record_parts(self, dirname, step, entries):
        bindings = []

        def split(items):
            data = lzma.compress(plain(items, compact=True), preset=XZ)
            if len(data) > MAX_BYTES:
                if len(items) == 1:
                    raise ValueError(f"{dirname}/{step}: one stream exceeds the file cap")
                half = len(items) // 2
                split(items[:half])
                split(items[half:])
                return
            basename = f"{step}-streams-{len(bindings) + 1:02}.json.xz"
            row = self.write(f"{dirname}/{basename}", data, records=True)
            bindings.append({**row, "path": basename})

        # Split by groups of streams so each companion is an ordinary JSON list.
        for start in range(0, len(entries), 60):
            split(entries[start:start + 60])
        return bindings

    def publication_records(self, source, dirname):
        index_file = source / "streams.json"
        index = parse(index_file)
        for step, descriptor in index["bundles"].items():
            original = source / step / "streams.json.xz"
            packed = self.checked_input(original, descriptor["published"])
            runs = self.checked_input(source / step / "runs.json", descriptor["runs_json"])
            filename = f"{dirname}/{step}.json.xz"
            normalized = self.relocate(original, lzma.decompress(packed), filename)
            streams = json.loads(normalized)
            entries = [{"name": name, **data} for name, data in streams.items()]
            record = {"schema": "t1x-dft-pilot-public-records/1", "step": step,
                      "source_pack": {"path": self.source(original), **descriptor["published"]},
                      "runs": json.loads(self.relocate(source / step / "runs.json", runs, filename)),
                      "record_parts": {"streams": self.record_parts(dirname, step, entries)}}
            self.write(filename, lzma.compress(plain(record, compact=True), preset=XZ), records=True)
        self.write(f"{dirname}/original-index.json.xz", lzma.compress(index_file.read_bytes(), preset=XZ),
                   records=True)

    def take(self, output, key, filename, *path):
        value = self.values[filename]
        for part in path:
            value = value[part]
        json_path = "$" + "".join(f"[{json.dumps(part)}]" for part in path)
        output[key] = {"value": value, "source_file": filename, "json_path": json_path}

    def summarize_level(self, directory, *, replay):
        def source(name):
            return f"{directory}/{name}.json.xz"

        out = {}
        for name, fields in {
            "stream_analyze": (("arms",), ("dataset_estimate", "ratios")),
            "engine_agreement": (("treatments", "df", "exceedances"), ("treatments", "direct", "exceedances")),
            "dataset_hours": (("arms",),),
            "startup_analyze": (("arms",),),
            "memory_peaks": (("arms",),),
            "fallback_accounting": (("production_routes",), ("fallback_production_ids_by_stream",),
                                    ("ratios", "after_paired_removal"), ("memory_check_counts",)),
        }.items():
            for field in fields:
                if name == "stream_analyze" and field == ("arms",):
                    for arm in self.values[source(name)]["arms"]:
                        for metric in ("chain", "steady_seconds", "iterations_p50"):
                            self.take(out, f"{arm}.{metric}", source(name), "arms", arm, metric)
                elif name == "memory_peaks":
                    for arm in self.values[source(name)]["arms"]:
                        for key in ("max_device_memory_mib_after", "max_sampled_device_memory_mib"):
                            self.take(out, f"{arm}.{key}", source(name), "arms", arm, key)
                elif name == "startup_analyze" and self.values[source(name)]["arms"]:
                    for arm in self.values[source(name)]["arms"]:
                        for cache in ("empty_cache", "warm_cache"):
                            self.take(out, f"{arm}.{cache}.overhead", source(name), "arms", arm, cache, "overhead")
                        self.take(out, f"{arm}.one_time_compilation", source(name), "arms", arm,
                                  "one_time_compilation_seconds")
                else:
                    self.take(out, name + "." + ".".join(field), source(name), *field)
                    if name in {"startup_analyze", "dataset_hours"} and "status" in self.values[source(name)]:
                        self.take(out, name + ".status", source(name), "status")
        if source("compare_runs") in self.values:
            self.take(out, "thread_comparison", source("compare_runs"), "arms")
        if replay:
            self.take(out, "replay_card_hours", source("route_classify"), "replay_elapsed", "card_hours")
            self.take(out, "maximum_replay_energy_delta", source("fallback_accounting"),
                      "replay_vs_measure", "energy_abs")
            self.take(out, "maximum_replay_force_delta", source("fallback_accounting"),
                      "replay_vs_measure", "force_component_max_abs")
            rounds = source("window_check_g4p_rounds")
            for arm in ("gpu4pyscf-df", "gpu4pyscf-direct"):
                self.take(out, f"{arm}.paired_round_window_control", rounds, "arms", arm, "window_comparisons")
            if directory == "l5":
                self.take(out, "l5_route_coverage", source("fallback_accounting"), "l5_route_coverage")
            for kind in SETS:
                filename = source(f"window_check_{kind}")
                self.take(out, f"{kind}.ratios", filename, "sensitivity", "ratios")
                self.take(out, f"{kind}.covered_stream_arms", filename, "fully_covered_uncorrected")
        self.summary[directory] = out

    def frozen_tool(self, folder, name):
        if name in {"diag_window_check_posthoc.py", "g4p_rounds.py", "g4p_window_sensitivity.py", "l5_route_coverage.py"}:
            return self.pilot / folder / name
        if name == "run_h100_route_replay.sh":
            return self.qz / STAGE / "remote" / name
        if name == "route_classify.py":
            return self.qz / "prep-replay-20261203" / name
        if name in {"fallback_accounting.py", "diag_window_check.py"}:
            return self.qz / "prep-replay-20261203" / folder / name
        return self.qz / "work-v8" / folder / name

    def windows(self):
        source = self.qz / "analysis/window-check-bb066df/windows-parsed.json"
        data = parse(source)
        lines = ["Known other activity during the measure Jobs (2026-12-03, UTC).",
                 "The paper session ran nothing on qz that day.",
                 "Activity by the user's own Codex sessions and by njzjz-bot on qz is unknown to us.", ""]
        for kind in (*SETS, "cpu_excluded"):
            lines.append(f"[{kind}]")
            for row in data[kind]:
                refs = ", ".join(f'{ref["file"]}:{ref["line"]}' for ref in row["source"])
                end = row["end"]
                if "end_by_level" in row:
                    end = ", ".join(f"L{level} {stamp}" for level, stamp in row["end_by_level"].items())
                flags = ", ".join(row.get("flags", []))
                node = f' node={row["node"]}' if "node" in row else ""
                split = f' split={row["split"]}' if "split" in row else ""
                lines.append(f'{row["start"]} to {end}  {row["label"]}; source_session={row["source_session"]}'
                             f'{node}{split}; source={refs}' + (f"; {flags}" if flags else ""))
            lines.append("")
        self.write("windows.txt", self.relative_text("\n".join(lines).rstrip() + "\n").encode())

    def build(self):
        source = Path(__file__).resolve().parent.parent
        for name in ("README.md", "prepare.sh", "tools/prepare_bundle.py"):
            self.write(name, (source / name).read_bytes())
        (self.output / "prepare.sh").chmod(0o755)
        main_protocol = self.pilot / "PROTOCOL.md"
        remeasure = self.pilot / "PROTOCOL-remeasure-draft.md"
        protocol = self.relocate(main_protocol, main_protocol.read_bytes(), "protocol/PROTOCOL.md")
        update = self.relocate(remeasure, remeasure.read_bytes(), "protocol/PROTOCOL.md")
        self.write("protocol/PROTOCOL.md", protocol.rstrip() + b"\n\n---\n\n" + update)
        for level in (3, 5):
            for name in ("gates", "caps"):
                filename = f"{name}-measure-wb97mv-l{level}"
                self.text(self.qz / f"work-v8/stream/{filename}-bb066df.json", f"protocol/{filename}.json")
        self.text(self.qz / "build-bb066df/build-receipts/build.json", "build/build.json")
        self.text(self.qz / "build-bb066df/campaign-config-g4p-latest.json", "build/campaign-config.json")
        build = parse(self.output / "build/build.json")
        config = parse(self.output / "build/campaign-config.json")
        configure = next(stage for stage in build["stages"] if stage["name"] == "configure")
        definitions = [arg for arg in configure["argv"] if arg.startswith("-D")]
        options = ["# Build and campaign configuration", "",
                   "The compiler definitions below come from the configure step in [build.json](build.json).",
                   "", "```text", *definitions, "```", "",
                   f"Native library SHA-256 is `{build['library_sha256']}`. "
                   f"Native source identity is `{build['native_source_identity']}`. "
                   f"The stationary-force AOT audit returned `{build['aot_audit']}`.",
                   "",
                   f"The GPU4PySCF site is `{config['gpu4pyscf_override']['site']}`. "
                   "The [campaign configuration](campaign-config.json) records the engine-specific "
                   "interpreters and environment. The relative paths use the original campaign root `${R}`.", ""]
        self.write("build/config-items.md", "\n".join(options).encode())
        for folder, names in TOOLS.items():
            for name in names:
                self.text(self.frozen_tool(folder, name), f"tools/{folder}/{name}")
        self.write("tools/manifest-v3.json.xz", (self.pilot / "manifest-v3.json.xz").read_bytes())
        self.windows()
        for level in (3, 5):
            live_dir = f"l{level}"
            old_dir = f"first-round-9d0b83c/l{level}"
            tag = f"measure-wb97mv-l{level}"
            for name in (*ANALYSIS, *(("compare_runs",) if level == 3 else ())):
                self.analysis(self.qz / f"analysis/{tag}-bb066df/{name}.json", f"{live_dir}/{name}.json.xz")
                previous = self.pilot / f"measure/{tag}-9d0b83c/{name}.json"
                old_name = f"{old_dir}/{name}.json.xz"
                if previous.is_file():
                    self.analysis(previous, old_name)
                elif level == 5 and name in {"startup_analyze", "dataset_hours"}:
                    old_stream = self.values[f"{old_dir}/stream_analyze.json.xz"]
                    values = {"status": "not_measured", "arms": {},
                              "reason": "The archived first-round L5 run has no startup pair."}
                    if name == "dataset_hours":
                        values["status"] = "steady_only"
                        values["arms"] = {arm: {"dataset_gpu_hours_steady": row["dataset_gpu_hours_steady"]}
                                          for arm, row in old_stream["dataset_estimate"]["arms"].items()}
                        values["source_file"] = "stream_analyze.json.xz"
                        values["source_json_path"] = "$.dataset_estimate.arms.*.dataset_gpu_hours_steady"
                    self.write(old_name, lzma.compress(plain(values), preset=XZ))
                    self.values[old_name] = values
                else:
                    raise FileNotFoundError(previous)
            results = self.qz / "analysis/route-replay-bb066df"
            replay_name = f"{live_dir}/route_classify.json.xz"
            elapsed = self.fragment(results / "card-hours.json", replay_name)["levels"][str(level)]
            self.analysis(results / f"classification-l{level}.json", replay_name,
                          updates={"replay_elapsed": elapsed})
            for build, directory, inferred in (("bb066df", live_dir, False), ("9d0b83c", old_dir, True)):
                original = results / f"accounting/{build}-l{level}/accounting.json"
                details = original.parent
                record_name = f"{directory}/fallback_accounting.json.xz"
                updates = {name.removesuffix(".json").replace("-", "_"): self.fragment(details / name, record_name)
                           for name in ("replay-delta-flags.json", "memory-marker-membership.json",
                                        "rxn6966-slowest.json", "scf-iteration-slow.json")
                           if (details / name).is_file()}
                if inferred:
                    updates["source"] = "inferred-from-bb066df-df-trace"
                elif level == 5:
                    updates["l5_route_coverage"] = self.fragment(details / "l5-route-coverage.json", record_name)
                self.analysis(original, record_name, updates=updates)
            round_dir = self.qz / f"analysis/window-check-bb066df/g4p-rounds/l{level}"
            round_name = f"{live_dir}/window_check_g4p_rounds.json.xz"
            round_source = round_dir / "window-check.json"
            paired = parse(round_source)
            sensitivity = self.fragment(round_dir / "ratio-sensitivity.json", round_name)
            frozen = self.values[f"{live_dir}/stream_analyze.json.xz"]["dataset_estimate"]["ratios"]
            sensitivity["summary"] = sensitivity_summary(sensitivity, frozen)
            union = self.fragment(round_dir / "union-round-control.json", round_name)
            union_name = "gpu_diag_or_build"
            if union["set"] != union_name or union_name in paired["windows"]:
                raise ValueError("unexpected union round-control receipt")
            for arm, row in paired["arms"].items():
                comparisons = row["window_comparisons"]
                if union_name in comparisons:
                    raise ValueError("union round-control comparison already exists")
                comparisons[union_name] = union["arms"][arm]
            self.analysis(round_source, round_name, updates={
                "ratio_sensitivity": sensitivity, "arms": paired["arms"],
                "windows": {**paired["windows"], union_name: union["windows"]},
            })
            for kind in SETS:
                window_dir = self.qz / f"analysis/window-check-bb066df/{kind}/l{level}"
                window_name = f"{live_dir}/window_check_{kind}.json.xz"
                self.analysis(window_dir / "window-check.json", window_name,
                              updates={"absolute_timings": self.fragment(window_dir / "absolute-timings.json", window_name),
                                       "windows_applied": self.fragment(window_dir / "windows-applied.json", window_name)})
            self.publication_records(self.qz / f"{STAGE}/local/records-l{level}-bb066df", f"{live_dir}/records")
            self.publication_records(self.pilot / f"measure/records-l{level}", f"{old_dir}/records")
            self.summarize_level(live_dir, replay=True)
            self.summarize_level(old_dir, replay=False)
        self.write("summary.json", plain(self.summary))
        self.write("records-manifest.json", plain({"schema": "t1x-records-manifest/1", "files": self.records,
                                                   "relativized_originals": self.originals}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True, help=f"local {CAMPAIGN} directory")
    parser.add_argument("--qz-root", type=Path, required=True, help="local mirror of the named qz campaign outputs")
    parser.add_argument("--output", type=Path, required=True, help="fresh local destination")
    options = parser.parse_args()
    output = options.output.resolve()
    output.mkdir()
    Bundle(options.pilot.resolve(), options.qz_root.resolve(), output).build()


if __name__ == "__main__":
    main()
