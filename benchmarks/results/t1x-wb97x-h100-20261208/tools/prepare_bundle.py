"""Build the Transition1x ωB97X H100 publication from completed, pinned results.

The re-measurement on build F (batch 20261208a) and the first measurement on 589b5c1 are read from
local copies of the run outputs. Nothing is timed. The frozen analyzers are imported from the pilot
directory; the only new computations are:
  * fallback_accounting.json.xz: the frozen `fallback_accounting.account` (the ωB97M-V tool) applied
    to a route classification read from the worker's untraced execution fields (F), or from the
    first measurement's native-route replay (589b5c1);
  * combined-108 engine agreement: the frozen `engine_agreement.agreement` over measure + extension;
  * a post-hoc paired removal of t1x:C3H3NO3/rxn6966:201 at L5, through the frozen estimator.
Absolute run paths are replaced by `${R}` (the qz campaign root), `${PILOT}`, `${GATE}`,
`${ATTEMPTS}` or `${LOCAL}` (a local analysis directory). Run with an interpreter that has NumPy.
"""
import argparse
from collections import defaultdict
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
import lzma
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile

MAX_BYTES = 1 << 20
XZ = 9 | lzma.PRESET_EXTREME
BATCH = "20261208a"
BUILD_F = {
    "revision": "5f8269e5c630855e07bde02e06caedecb14d4ffb",
    "library_sha256": "61fdb2c2936cf2ff7f23a28e120f142fd41f8effae27966f493dbe93ab32b6e4",
    "native_source_identity": "50b5e8a04e177b0d93a8f0acf7f40d027be0c41ccd84a6689d6b410a7d9607c9",
    "worker_sha256": "75930d71ef69cc03e081812f8f733f42d6114d24a24f1ec5e563e522febb44a2",
}
MANIFEST_SHA = "de892a63c93977dfbff1095d31bfa58e0f5c4715aafcf866bd2377d0d249dddf"
DIAGNOSIS_REVISION = "8a9f3f62835edc8e4ac2c6002f7b6e47a12d4ec0"  # pilot commit of the post-hoc REPORT.md
WB97MV = "t1x-wb97mv-h100-20261203"
# name: (block, level, output directory, timed steps in the archive set)
RUNS = {
    "measure-l3": ("measure", 3, "l3", ("measure", "startup-empty", "startup-warm", "threads-1", "threads-8")),
    "measure-l5": ("measure", 5, "l5", ("measure", "startup-empty", "startup-warm")),
    "extension-l3": ("extension", 3, "extension/l3", ("extension",)),
    "extension-l5": ("extension", 5, "extension/l5", ("extension",)),
}
ANALYSES = {  # published name: file in the frozen analysis output directory
    "stream_analyze": "stream_analyze.json", "estimate": "estimate.json",
    "engine_agreement": "engine_agreement.json", "memory_peaks": "memory_peaks.json",
    "device_memory": "device_memory.json", "label_comparison": "label_comparison.json.xz",
    "route_counters": "routes.json", "check": "check.json", "startup_analyze": "startup_analyze.json",
    "dataset_hours": "dataset_hours.json", "compare_runs": "compare_runs.json",
}
FIRST_ANALYSES = ("stream_analyze", "engine_agreement", "cap_sensitivity", "dataset_hours", "startup_analyze",
                  "memory_peaks", "warm_cache_ratios", "compare_runs")
STREAM_TOOLS = ("stream_analyze.py", "preliminary_estimate.py", "engine_agreement.py", "memory_peaks.py",
                "startup_analyze.py", "dataset_hours.py", "compare_runs.py", "fallback_accounting.py",
                "run_streams.py", "dft_stream.py", "bse_inputs.py", "ks_execution_readback.py")
REMEASURE_TOOLS = ("run-remeasure-F.sh", "analyze-remeasure-F.sh", "reduce-remeasure-F.py",
                   "verify-block-inputs.py", "frozen-SHA256SUMS", "REVIEW-launcher-20261208.md",
                   "REVIEW-analysis-20261208.md")
OUTLIER = ("C3H3NO3/rxn6966", "t1x:C3H3NO3/rxn6966:201")
ARMS = ("gqc-df", "gpu4pyscf-df", "gqc-direct", "gpu4pyscf-direct")
# Character classes keep this file from matching its own patterns.
FORBIDDEN = (r"/inspir[e]/", r"/User[s]/", r"/privat[e]/", r"/hom[e]/", r"czx[s]\d", r"[a-z0-9._-]+[@][a-z0-9-]+\.[a-z.]+",
             r"https?://\S*(noteboo[k]|prox[y]|jupyte[r])", r"beare[r]", r"toke[n]", r"cooki[e]",
             r"/tmp/claud[e]-", r"created.?b[y]", r"creato[r]")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def identity(data):
    return {"bytes": len(data), "sha256": sha(data)}


def plain(value, *, compact=False):
    kwargs = {"separators": (",", ":")} if compact else {"indent": 1}
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, **kwargs) + "\n").encode()


def encode(value):  # compact_records.py member encoding
    return (json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n").encode()


def close(a, b, rel=1e-12):
    """Equal structure; floats equal to `rel` (the first measurement was analysed on another host)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k], rel) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(close(x, y, rel) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return abs(a - b) <= rel * max(abs(a), abs(b))
    return a == b


def module(name, path):
    spec = spec_from_file_location(name, path)
    loaded = module_from_spec(spec)
    sys.modules[name] = loaded
    spec.loader.exec_module(loaded)
    return loaded


class Bundle:
    def __init__(self, options):
        self.pilot, self.gate, self.attempts = options.pilot, options.gate, options.attempts
        self.output = options.output
        self.wb97mv = options.wb97mv
        self.redact = [item.split("=", 1) for item in options.redact]
        self.forbid = [re.compile(p, re.I) for p in (*FORBIDDEN, *map(re.escape, options.forbid))]
        context = (self.attempts / f"measure-l3--{BATCH}/job-context.txt").read_text()
        match = re.search(r"(/inspir[e]/\S+)/stage2/round2/remeasure-F/run-remeasure-F\.sh", context)
        if not match or not match[1].endswith("dft-t1x-20261201"):
            raise ValueError("cannot read the campaign root from the measure-l3 job context")
        self.qz_root = match[1]
        self.locals = sorted({str(self.pilot): "${PILOT}", str(self.gate): "${GATE}",
                              str(self.attempts): "${ATTEMPTS}"}.items(), key=lambda kv: -len(kv[0]))
        sys.path.insert(0, str(self.pilot / "stream"))
        self.frozen = module("stream_analyze", self.pilot / "stream/stream_analyze.py")
        self.agreement = module("engine_agreement", self.pilot / "stream/engine_agreement.py")
        self.fallback = module("fallback_accounting", self.pilot / "stream/fallback_accounting.py")
        self.routes = module("final_route_report", self.pilot / "stage2/round2/notebook-prep/final-route-report.py")
        raw = lzma.decompress((self.pilot / "manifest-v3.json.xz").read_bytes())
        if sha(raw) != MANIFEST_SHA:
            raise ValueError("manifest-v3.json.xz is not the registered manifest")
        self.manifest = json.loads(raw)
        self.tmp = Path(tempfile.mkdtemp(prefix="t1x-wb97x-h100-"))
        self.records, self.originals, self.summary, self.written = [], [], {}, []

    # -- output -------------------------------------------------------------------------------
    def write(self, name, data, *, records=False):
        if len(data) > MAX_BYTES:
            raise ValueError(f"{name}: {len(data)} bytes exceeds 1 MiB")
        path = self.output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            handle.write(data)
        row = {"path": name, **identity(data)}
        if records:
            self.records.append(row)
        self.written.append(name)
        return row

    def xz(self, name, value):
        self.write(name, lzma.compress(plain(value, compact=True), preset=XZ))

    def relative(self, text):
        for prefix, marker in self.locals:
            text = text.replace(prefix, marker)
        text = re.sub(r"(?:/private)?/tmp/claud[e]-[0-9]+/[^/\s'\"]+/[^/\s'\"]+/scratchpad", "${LOCAL}", text)

        def replace(match):
            relative = os.path.relpath(match[0], self.qz_root)
            return "${R}" if relative == "." else "${R}/" + relative
        text = re.sub(r"/inspir[e]/[^{}\s'\"`(),:;\]\\]+", replace, text)
        for old, new in self.redact:
            text = text.replace(old, new)
        return text

    def source(self, path):
        text = str(path)
        for prefix, marker in self.locals:
            if text.startswith(prefix):
                return marker + text[len(prefix):]
        raise ValueError(f"{path}: outside the named inputs")

    def relocate(self, path, data, name, *, tidy=False):
        text = self.relative(data.decode())
        if path.suffix == ".sh":  # a pinned campaign root becomes a required variable
            text = re.sub(r"^(\s*)R=\$\{R\}$", r"\1R=${R:?Set R to the absolute qz campaign root}", text, flags=re.M)
        if tidy and text:  # the repository's whitespace hooks: no trailing blanks, one final newline
            text = "\n".join(line.rstrip() for line in text.splitlines()).rstrip("\n") + "\n"
        updated = text.encode()
        if updated != data:
            self.originals.append({"source_file": self.source(path), "output_file": name, **identity(data)})
        return updated

    def text(self, path, name, data=None):
        self.write(name, self.relocate(path, path.read_bytes() if data is None else data, name, tidy=True))

    def json_xz(self, path, name, *, updates=None):
        raw = path.read_bytes()
        if path.suffix == ".xz":
            raw = lzma.decompress(raw)
        data = self.relocate(path, raw, name)
        value = json.loads(data)
        if updates:
            value.update(updates)
            data = plain(value, compact=True)
        self.write(name, lzma.compress(data, preset=XZ))
        return value

    # -- records ------------------------------------------------------------------------------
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

        for start in range(0, len(entries), 60):
            split(entries[start:start + 60])
        return bindings

    def archive_records(self, name, step, dirname):
        """Pack one step archive as compact_records.py does, then write the public record parts."""
        archive = self.attempts / f"{name}--{BATCH}/{step}-records.tar.gz"
        extract = self.tmp / "runs" / name
        extract.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive) as tar:
            tar.extractall(extract, filter="data")
        root = extract / step
        runs, members = {}, {}
        for path in sorted(root.glob("*/summary.json")):
            original = {m: path.with_name(m).read_bytes() for m in ("records.jsonl", "summary.json")}
            local = path.parent.name
            records = [json.loads(self.relative(line.decode())) for line in original["records.jsonl"].splitlines()]
            summary = json.loads(self.relative(original["summary.json"].decode()))
            runs[local] = {"records": records, "summary": summary}
            published = {"records.jsonl": b"".join(encode(r) for r in records), "summary.json": encode(summary)}
            members[local] = {m: {"original": identity(original[m]), "published": identity(published[m])}
                              for m in original}
        run_list = (root / "runs.json").read_bytes()
        packed = encode(runs)
        index = {"schema": "t1x-dft-pilot-streams/1", "bundles": {step: {
            "published": identity(lzma.compress(packed, preset=9)), "runs_json": identity(run_list),
            "runs": members}}}
        environment = extract / f"{step}.environment.jsonl"
        receipt = ([json.loads(self.relative(line)) for line in environment.read_text().splitlines()]
                   if environment.is_file() else None)
        record = {"schema": "t1x-dft-pilot-public-records/1", "step": step,
                  "source_archive": {"path": self.source(archive), **identity(archive.read_bytes())},
                  "source_pack": {"path": None, "note": "compact_records.py pack of the archive, not stored",
                                  **index["bundles"][step]["published"]},
                  "runs": json.loads(self.relative(run_list.decode())),
                  "launch_environment": receipt,
                  "record_parts": {"streams": self.record_parts(
                      dirname, step, [{"name": k, **v} for k, v in runs.items()])}}
        self.write(f"{dirname}/{step}.json.xz", lzma.compress(plain(record, compact=True), preset=XZ), records=True)
        self.write(f"{dirname}/{step}-original-index.json.xz", lzma.compress(plain(index), preset=XZ), records=True)
        return root

    def packed_records(self, source, dirname):
        """Publish an existing compact_records.py pack (the first measurement)."""
        index_file = source / "streams.json"
        index = json.loads(index_file.read_bytes())
        for step, descriptor in index["bundles"].items():
            original = source / step / "streams.json.xz"
            packed = original.read_bytes()
            runs_json = (source / step / "runs.json").read_bytes()
            if identity(packed) != descriptor["published"] or identity(runs_json) != descriptor["runs_json"]:
                raise ValueError(f"{original}: packed-record identity mismatch")
            streams = json.loads(self.relocate(original, lzma.decompress(packed), f"{dirname}/{step}.json.xz"))
            record = {"schema": "t1x-dft-pilot-public-records/1", "step": step,
                      "source_pack": {"path": self.source(original), **descriptor["published"]},
                      "runs": json.loads(self.relative(runs_json.decode())),
                      "record_parts": {"streams": self.record_parts(
                          dirname, step, [{"name": k, **v} for k, v in streams.items()])}}
            self.write(f"{dirname}/{step}.json.xz", lzma.compress(plain(record, compact=True), preset=XZ),
                       records=True)
        self.write(f"{dirname}/original-index.json.xz", lzma.compress(index_file.read_bytes(), preset=XZ),
                   records=True)

    # -- computations through the frozen tools -----------------------------------------------
    def manifest_for(self, block):
        """The frozen fallback accounting reads the block named `measure`; point it at `block`."""
        blocks = dict(self.manifest["blocks"])
        if block == "combined":
            blocks["combined"] = blocks["measure"] + blocks["extension"]
        blocks["measure"] = blocks[block]
        return {**self.manifest, "blocks": blocks}

    def gates_caps(self, level):
        stream = self.pilot / "stream"
        return tuple(json.loads((stream / f"{kind}-measure-wb97x-l{level}-589b5c1.json").read_text())
                     for kind in ("gates", "caps"))

    def untraced_classification(self, root, cohort):
        rows = []
        for directory in sorted(root.glob("*--gqc-df")):
            for row in self.routes.read_worker_run(directory, BUILD_F, cohort):
                if row["observed"]:
                    stream = json.loads((directory / "summary.json").read_text())["stream"]
                    rows.append({"stream": stream, "id": row["id"], "role": row["role"],
                                 "fallback": row["engaged"]["df_exact_erf_fallback"]})
        return {"schema": "t1x-dft-route-classification/1", "source": "untraced-worker-record",
                "field": "ks_execution_readback.execution_observation(require_shared_gate=True)"
                         ".engaged.df_exact_erf_fallback", "structures": rows}

    def accounting(self, build, level, root, manifest, classification, label, inputs):
        gates, caps = self.gates_caps(level)
        arms = self.fallback.load_measure(root, manifest, gates)
        out = Path(tempfile.mkdtemp(dir=self.tmp))
        report = self.fallback.account(build, level, Path(label), classification, manifest, caps, out, arms)
        report["inputs"] = inputs
        return report

    def removal(self, root, manifest, block, ids_by_stream):
        """Post hoc: drop the named production IDs from all four arms, rerun dataset_estimate."""
        arms = self.frozen.load(root)
        baseline = self.frozen.dataset_estimate({a: self.frozen.arm_report(s) for a, s in arms.items()},
                                                manifest, block)
        changes = {(arm, stream): dict.fromkeys(ids, True) for stream, ids in ids_by_stream.items() for arm in ARMS}
        view = self.fallback.view(arms, Path(tempfile.mkdtemp(dir=self.tmp)) / "view", changes, remove=True)
        after = self.frozen.dataset_estimate({a: self.frozen.arm_report(s) for a, s in view.items()},
                                             manifest, block)
        return baseline, after

    # -- assembly -----------------------------------------------------------------------------
    def build(self):
        here = Path(__file__).resolve().parent.parent
        for name in ("README.md", "prepare.sh", "tools/prepare_bundle.py", "optimization/README.md",
                     "diagnosis-post-hoc/README.md"):
            self.write(name, (here / name).read_bytes())
        (self.output / "prepare.sh").chmod(0o755)
        self.protocol()
        self.build_receipts()
        self.config_items()
        self.tools()
        analysis = self.pilot / "stage2/round2/remeasure-F/results/analysis"
        roots = {}
        for name, (block, level, dirname, steps) in RUNS.items():
            for step in steps:
                root = self.archive_records(name, step, f"{dirname}/records")
                if step == block:
                    roots[name] = root
            published = {}
            for key, filename in ANALYSES.items():
                path = analysis / name / filename
                if path.is_file():
                    updates = None
                    if key == "stream_analyze" and block != "measure":
                        updates = self.estimate_update(roots[name], block, analysis / name / "estimate.json")
                    published[key] = self.json_xz(path, f"{dirname}/{key}.json.xz", updates=updates)
            self.check_agreement(roots[name], level, published["engine_agreement"], name)
            manifest = self.manifest_for(block)
            classification = self.untraced_classification(roots[name], name)
            report = self.accounting("5f8269e", level, roots[name], manifest, classification, f"RUN/{block}", {
                "manifest": "tools/manifest-v3.json.xz" + ("" if block == "measure" else f" (block {block})"),
                "gates": f"protocol/gates-measure-wb97x-l{level}-589b5c1.json",
                "caps": f"protocol/caps-measure-wb97x-l{level}-589b5c1.json",
                "classification": classification["source"] + ": " + classification["field"]})
            if not close(report["ratios"]["all_production"],
                         {k: v for k, v in published["estimate"]["ratios"].items() if k.startswith("gqc-df_")}):
                raise ValueError(f"{name}: accounting baseline differs from the published estimate")
            self.xz(f"{dirname}/fallback_accounting.json.xz", report)
            self.receipts(name, block, steps)
            self.summarize(dirname, published, report)
        for level in (3, 5):
            self.combined(level, roots, analysis)
        self.sensitivity(roots["measure-l5"])
        self.same_block_as_wb97mv()
        for level in (3, 5):
            self.first_round(level)
        self.optimization()
        self.diagnosis()
        self.activity()
        self.write("summary.json", plain(self.summary))
        self.write("records-manifest.json", plain({"schema": "t1x-records-manifest/1", "files": self.records,
                                                   "relativized_originals": self.originals}))
        self.scan()
        lines = []
        for name in sorted(self.written):
            lines.append(f"{sha((self.output / name).read_bytes())}  {name}")
        self.write("sha256.txt", ("\n".join(lines) + "\n").encode())

    def estimate_update(self, root, block, estimate_path):
        """The frozen stream_analyze.main writes `dataset_estimate` only for block `measure`. For the
        extension and combined blocks the same function's output is estimate.json (preliminary_estimate.py).
        After recomputing it from the published records, copy it under the same key, so every block
        is read through one path."""
        estimate = json.loads(estimate_path.read_text())
        arms = self.frozen.load(root)
        recomputed = self.frozen.dataset_estimate({a: self.frozen.arm_report(s) for a, s in arms.items()},
                                                  self.manifest_for("combined"), block)
        if not close(recomputed, estimate):
            raise ValueError(f"{estimate_path}: records do not reproduce the published estimate")
        return {"dataset_estimate": estimate,
                "dataset_estimate_source": "estimate.json.xz of this directory: preliminary_estimate.py, "
                                           "the frozen stream_analyze.dataset_estimate applied to block "
                                           f"'{block}'; added at publication, recomputed from records/"}

    def check_agreement(self, root, level, published, name):
        caps = self.gates_caps(level)[1]["caps"]
        recomputed = self.agreement.agreement(self.frozen.load(root), caps)
        if recomputed != published["treatments"]:
            raise ValueError(f"{name}: records do not reproduce the published engine agreement")

    def summarize(self, dirname, published, report):
        estimate = published["estimate"]
        out = {"ratios": {k: {"value": v["value"], "ci95": v["ci95"]} for k, v in estimate["ratios"].items()},
               "ratios_source": f"{dirname}/estimate.json.xz $.ratios",
               "chains": {arm: published["stream_analyze"]["arms"][arm]["chain"] for arm in ARMS},
               "chains_source": f"{dirname}/stream_analyze.json.xz $.arms.*.chain",
               "cap_exceedances": {jk: published["engine_agreement"]["treatments"][jk]["exceedances"]["ids"]
                                   for jk in ("df", "direct")},
               "cap_exceedances_source": f"{dirname}/engine_agreement.json.xz $.treatments.*.exceedances.ids",
               "df_exact_lr_fallback_production": report["production_routes"],
               "df_after_paired_fallback_removal_post_hoc": {
                   k: {"value": v["value"], "ci95": v["ci95"]}
                   for k, v in report["ratios"]["after_paired_removal"].items()},
               "fallback_source": f"{dirname}/fallback_accounting.json.xz"}
        if "dataset_hours" in published:
            out["dataset_hours_warm_cache"] = {arm: row["dataset_gpu_hours"]
                                               for arm, row in published["dataset_hours"]["arms"].items()}
            out["dataset_hours_source"] = f"{dirname}/dataset_hours.json.xz $.arms.*.dataset_gpu_hours"
        self.summary[dirname] = out

    def combined(self, level, roots, analysis):
        dirname = f"combined-108/l{level}"
        source = analysis / f"combined-l{level}"
        links = self.tmp / f"combined-l{level}"
        links.mkdir()
        for name in (f"measure-l{level}", f"extension-l{level}"):
            for directory in roots[name].iterdir():
                if directory.is_dir():
                    (links / directory.name).symlink_to(directory)
        estimate = self.json_xz(source / "estimate.json", f"{dirname}/estimate.json.xz")
        self.json_xz(source / "stream_analyze.json.xz", f"{dirname}/stream_analyze.json.xz",
                     updates=self.estimate_update(links, "combined", source / "estimate.json"))
        caps = self.gates_caps(level)[1]["caps"]
        treatments = self.agreement.agreement(self.frozen.load(links), caps)
        self.xz(f"{dirname}/engine_agreement.json.xz", {"schema": "t1x-dft-pilot-engine-agreement/1",
                                                        "root": "RUN/measure + RUN/extension",
                                                        "treatments": treatments})
        self.summary[dirname] = {
            "ratios": {k: {"value": v["value"], "ci95": v["ci95"]} for k, v in estimate["ratios"].items()},
            "ratios_source": f"{dirname}/estimate.json.xz $.ratios",
            "streams_per_bin": estimate["streams_per_bin"],
            "cap_exceedances": {jk: treatments[jk]["exceedances"]["ids"] for jk in ("df", "direct")}}

    def sensitivity(self, root):
        stream, sid = OUTLIER
        manifest = self.manifest_for("measure")
        baseline, after = self.removal(root, manifest, "measure", {stream: [sid]})
        published = json.loads(lzma.decompress((self.output / "l5/estimate.json.xz").read_bytes()))
        if not close(baseline["ratios"], published["ratios"]):
            raise ValueError("L5 records do not reproduce the published estimate")
        value = {"post_hoc": True, "block": "measure", "level": 5,
                 "removed": {"id": sid, "stream": stream, "arms": list(ARMS)},
                 "reason": "both GenerativeQC arms exceeded the frozen engine-agreement caps on this configuration",
                 "estimator": "stream_analyze.dataset_estimate (frozen), records edited with "
                              "fallback_accounting.view(remove=True)",
                 "all_configurations": {"ratios": baseline["ratios"], "streams_per_bin": baseline["streams_per_bin"]},
                 "after_paired_removal": {"ratios": after["ratios"], "streams_per_bin": after["streams_per_bin"],
                                          "streams_missing_from_an_arm": after["streams_missing_from_an_arm"]},
                 "bootstrap": after["bootstrap"]}
        self.xz("l5/sensitivity_rxn6966_201.json.xz", value)
        self.summary["l5"]["rxn6966_201_paired_removal_post_hoc"] = {
            k: {"value": v["value"], "ci95": v["ci95"]} for k, v in after["ratios"].items()}

    def first_round(self, level):
        dirname = f"first-round-589b5c1/l{level}"
        measure = self.pilot / f"measure/measure-wb97x-l{level}-589b5c1"
        published = {}
        for key in FIRST_ANALYSES:
            path = measure / f"{key}.json"
            if path.is_file():
                published[key] = self.json_xz(path, f"{dirname}/{key}.json.xz")
        self.json_xz(measure / "label_comparison.json.xz", f"{dirname}/label_comparison.json.xz")
        replay = self.pilot / "measure/route-replay-wb97x-589b5c1"
        self.json_xz(replay / f"accounting-l{level}.json", f"{dirname}/route_replay_accounting.json.xz")
        sidecar = self.json_xz(replay / f"classification-l{level}.json", f"{dirname}/route_classify.json.xz")
        classification = {"schema": "t1x-dft-route-classification/1", "source": "native-route-replay",
                          "structures": [{"stream": r["stream"], "id": r["id"], "role": r["role"],
                                          "fallback": r["route"] == "exact"} for r in sidecar["structures"]
                                         if r["route"] in ("exact", "fitted")]}
        records = self.pilot / f"measure/records-wb97x-l{level}-589b5c1"
        report = self.accounting("589b5c1", level, records / "measure", self.manifest, classification, "RUN/measure", {
            "manifest": "tools/manifest-v3.json.xz",
            "gates": f"protocol/gates-measure-wb97x-l{level}-589b5c1.json",
            "caps": f"protocol/caps-measure-wb97x-l{level}-589b5c1.json",
            "classification": "route_classify.json.xz (native-route replay; exact -> fallback, fitted -> fitted)"})
        frozen = published["stream_analyze"]["dataset_estimate"]["ratios"]
        if not close(report["ratios"]["all_production"], {k: v for k, v in frozen.items() if k.startswith("gqc-df_")}):
            raise ValueError(f"{dirname}: accounting baseline differs from stream_analyze")
        original = json.loads(lzma.decompress((self.output / f"{dirname}/route_replay_accounting.json.xz").read_bytes()))
        removed = report["ratios"]["after_paired_removal"]
        if not close({k: removed[k] for k in original["cold"]["without_exact"]}, original["cold"]["without_exact"]):
            raise ValueError(f"{dirname}: paired removal differs from the first measurement's replay accounting")
        self.xz(f"{dirname}/fallback_accounting.json.xz", report)
        self.packed_records(records, f"{dirname}/records")
        for name in ("platform-job.json", "job-context.txt", "build-identity.txt"):
            self.text(measure / name, f"{dirname}/receipts/{name}")
        self.write(f"{dirname}/receipts/steps.tsv", self.steps(measure, ("measure", "startup-empty",
                                                                           "startup-warm", "threads-1", "threads-8")))
        self.summary[dirname] = {
            "ratios": {k: {"value": v["value"], "ci95": v["ci95"]} for k, v in frozen.items()},
            "ratios_source": f"{dirname}/stream_analyze.json.xz $.dataset_estimate.ratios",
            "chains": {arm: published["stream_analyze"]["arms"][arm]["chain"] for arm in ARMS},
            "df_exact_lr_fallback_production": report["production_routes"],
            "df_after_paired_fallback_removal_post_hoc": {
                k: {"value": v["value"], "ci95": v["ci95"]} for k, v in report["ratios"]["after_paired_removal"].items()}}

    def steps(self, directory, steps):
        rows = ["step\tstarted_utc\tfinished_utc\texit"]
        for step in steps:
            files = [directory / f"{step}.{kind}" for kind in ("started", "finished", "exit")]
            if any(path.is_file() for path in files):
                rows.append("\t".join((step, *(p.read_text().strip() if p.is_file() else "" for p in files))))
        return ("\n".join(rows) + "\n").encode()

    def receipts(self, name, block, steps):
        source = self.attempts / f"{name}--{BATCH}"
        target = f"receipts/{name}"
        for filename in ("job-context.txt", "barrier.txt", "frozen-check.txt", "inputs-check.json",
                         "short-inputs-check.json", "snapshot-native-readback.json", "container-baseline.json"):
            if (source / filename).is_file():
                self.text(source / filename, f"{target}/{filename}")
        self.write(f"{target}/steps.tsv", self.steps(source, ("job", "build-identity", *steps)))

    def protocol(self):
        for name, target in (("PROTOCOL.md", "PROTOCOL.md"),
                             ("PROTOCOL-wb97x-measure-draft.md", "PROTOCOL-wb97x-measure.md"),
                             ("stage2/round2-design/ADDENDUM22-remeasure-jobs-on-F.md",
                              "ADDENDUM22-remeasure-on-F.md"),
                             ("PROTOCOL-wb97x-draft.md", "PROTOCOL-wb97x-build.md"),
                             ("protocol/g4p_direct_profile.py", "g4p_direct_profile.py"),
                             ("tune/quick6/g4p-direct-profile-B3LYP.json", "g4p-direct-profile-B3LYP.json"),
                             ("tune/quick6/g4p-direct-profile-HYB_GGA_XC_WB97X.json",
                              "g4p-direct-profile-HYB_GGA_XC_WB97X.json")):
            self.text(self.pilot / name, f"protocol/{target}")
        for level in (3, 5):
            for kind in ("gates", "caps"):
                filename = f"{kind}-measure-wb97x-l{level}-589b5c1.json"
                self.text(self.pilot / "stream" / filename, f"protocol/{filename}")

    def build_receipts(self):
        nb1 = self.gate / "nb1-build"
        for name, target in (("build-entry-gate-on-F.json", "build.json"),
                             ("campaign-config-entry-gate-on-F.json", "campaign-config.json"),
                             ("reference-environment-entry-gate-on-F.json", "reference-environment.json"),
                             ("toolchain-entry-gate-on-F.txt", "toolchain.txt"),
                             ("aot-audit-entry-gate-on-F.json", "aot-audit.json"),
                             ("snapshot-native-readback-entry-gate-on-F.json", "snapshot-native-readback.json"),
                             ("source-entry-gate-on-F.json", "source.json")):
            self.text(nb1 / name, f"build/{target}")
        config = json.loads((self.output / "build/campaign-config.json").read_bytes())
        if sha((nb1 / "campaign-config-entry-gate-on-F.json").read_bytes()) != \
                "c1bb808a20e4cb23b36350767a2161bab6f558c0c17170bc206d7020928a41a2" \
                or config["library_sha256"] != BUILD_F["library_sha256"]:
            raise ValueError("unexpected campaign configuration for build F")
        self.text(self.pilot / "stage2/round2/receipts/final-master-F/RESULTS.md", "build/qualification-F.md")
        old = self.pilot / "build-589b5c1"
        for name in ("build.json", "build-acceptance.json", "campaign-config-g4p-latest.json"):
            self.text(old / name, f"first-round-589b5c1/build/{name}")

    def config_items(self):
        """Configure options of build F with local paths reduced to the tool name, and the differences
        from the ωB97M-V build bb066df (read from that publication's build.json)."""
        def configure(build):
            stage = next(stage for stage in build["stages"] if stage.get("name") == "configure")
            return [a for a in stage["argv"] if a.startswith("-D")]

        def strip(option):
            key, _, value = option.partition("=")
            if "/" in value and ";" not in value:
                value = "<path>/" + value.rstrip("/").rsplit("/", 1)[-1]
            return f"{key}={value}"

        build = json.loads((self.output / "build/build.json").read_bytes())
        old = json.loads((self.wb97mv / "build/build.json").read_bytes())
        f_options, old_options = configure(build), configure(old)
        f_keys = {o.split("=", 1)[0]: o for o in f_options}
        old_keys = {o.split("=", 1)[0]: o for o in old_options}
        changed = [k for k in f_keys if k in old_keys and strip(f_keys[k]) != strip(old_keys[k])]
        added = [k for k in f_keys if k not in old_keys]
        removed = [k for k in old_keys if k not in f_keys]
        audit = json.loads((self.output / "build/aot-audit.json").read_bytes())["primary"]
        rows = [(a["name"], a["functional"], "stationary force library", a["driver_ptx_jit_required"])
                for a in audit["artifacts"]]
        rows += [(a["name"], a["functional"], "native library (`library_sha256`)", a["driver_ptx_jit_required"])
                 for a in audit["native_artifacts"]]
        if any(required for *_, required in rows) or build["aot_audit"] != "PASS":
            raise ValueError("build F AOT audit is not the recorded PASS without driver JIT")
        lines = [
            "# Build F configuration", "",
            f"Build F is GenerativeQC `{BUILD_F['revision']}`. The options below are the configure step of",
            "[build.json](build.json), with local paths reduced to the tool name (`<path>/`).", "",
            "```text", *map(strip, f_options), "```", "",
            f"## Differences from the ωB97M-V build `bb066df` (`../../{WB97MV}/build/build.json`)", ""]
        for key in added:
            lines.append(f"- added: `{strip(f_keys[key])}`")
        for key in changed:
            lines.append(f"- changed: `{strip(old_keys[key])}` → `{strip(f_keys[key])}`")
        for key in removed:
            lines.append(f"- removed: `{strip(old_keys[key])}`")
        if not (added or changed or removed):
            lines.append("- none")
        lines += [
            "", "Defaults of these options at revision `5f8269e5c` (read from the source, not measured):",
            "- `GENERATIVEQC_ENABLE_AUTOMATIC_XC_CUDA_AOT` defaults to `ON` when CUDA is enabled"
            " (`CMakeLists.txt`, lines 367–368).",
            "- `GENERATIVEQC_AUTOMATIC_XC_CUDA_FUNCTIONALS` defaults to empty, which selects the full automatic"
            " catalog (`CMakeLists.txt`, lines 44–45). Build F selects `WB97X` only.",
            "- `GENERATIVEQC_STATIONARY_AOT_PROFILES` defaults to `auto`"
            " (`cmake/GenerativeQCStationaryProfiles.cmake`, line 9). Build F gives an explicit list.",
            "", "## Ahead-of-time artifacts", "",
            f"The AOT audit ([aot-audit.json](aot-audit.json)) returned `{build['aot_audit']}` for `sm_90`:", "",
            "| Profile | Functional code | Where | Driver PTX JIT required |", "| --- | --- | --- | --- |"]
        lines += [f"| `{n}` | {c} | {w} | {str(r).lower()} |" for n, c, w, r in rows]
        lines += ["", "The campaign's build protocol ([PROTOCOL-wb97x-build.md](../protocol/PROTOCOL-wb97x-build.md))"
                  " names `libxc_262154_rks` as the ωB97X force profile.", ""]
        self.write("build/config-items.md", "\n".join(lines).encode())

    def same_block_as_wb97mv(self):
        """Is the measure block the one timed for ωB97M-V? Compare the manifests and the record IDs."""
        from importlib import import_module
        sys.path.insert(0, str(self.wb97mv.parents[2]))
        load_record = import_module("tools.generativeqc_validation.record").load_record
        theirs = lzma.decompress((self.wb97mv / "tools/manifest-v3.json.xz").read_bytes())
        result = {"manifest_sha256": {"this": MANIFEST_SHA, WB97MV: sha(theirs)}, "levels": {}}
        for level in ("l3", "l5"):
            sets = []
            for root in (self.output, self.wb97mv):
                record = load_record(root / level / "records/measure.json.xz")
                ids = defaultdict(set)
                for entry in record["streams"]:
                    stream, arm = entry["name"].split("--")
                    for row in entry["records"]:
                        ids[(arm, row["role"])].add((stream, row["id"]))
                sets.append(ids)
            rows = {}
            for key in sorted(sets[0]):
                rows[f"{key[0]}/{key[1]}"] = {"this": len(sets[0][key]), WB97MV: len(sets[1].get(key, ())),
                                              "identical": sets[0][key] == sets[1].get(key)}
            result["levels"][level] = rows
        result["identical"] = (sha(theirs) == MANIFEST_SHA and
                               all(r["identical"] for rows in result["levels"].values() for r in rows.values()))
        self.summary["measure_block_vs_wb97mv"] = result

    def tools(self):
        for name in STREAM_TOOLS:
            self.text(self.pilot / "stream" / name, f"tools/stream/{name}")
        self.text(self.pilot / "remote/launch_streams_checked.py", "tools/remote/launch_streams_checked.py")
        for name in REMEASURE_TOOLS:
            self.text(self.pilot / "stage2/round2/remeasure-F" / name, f"tools/remeasure/{name}")
        self.text(self.pilot / "stage2/round2/notebook-prep/final-route-report.py",
                  "tools/remeasure/final-route-report.py")
        self.text(self.pilot / "compact_records.py", "tools/compact_records.py")
        self.write("tools/manifest-v3.json.xz", (self.pilot / "manifest-v3.json.xz").read_bytes())

    def optimization(self):
        results = self.gate / "results"
        self.text(results / "GATE-RESULT-entry-gate-on-F.md", "optimization/entry-gate-F/GATE-RESULT.md")
        analysis = results / "all/analysis"
        self.json_xz(analysis / "gate-result.json", "optimization/entry-gate-F/gate-result.json.xz")
        for grid in ("tune-l3", "tune-l5", "dev-l3", "dev-l5"):
            self.json_xz(analysis / f"{grid}-estimate.json", f"optimization/entry-gate-F/{grid}-estimate.json.xz")
        for level in (3, 5):
            self.json_xz(self.pilot / f"stage2/phase-a/local/tune-l{level}-estimate.json",
                         f"optimization/goal-round-1-589b5c1/tune-l{level}-estimate.json.xz")
        self.text(self.pilot / "OPTIMIZATION-LOG-wb97x.md", "optimization/OPTIMIZATION-LOG-stage1.md")

    def diagnosis(self):
        """The post-hoc diagnosis directory exactly as committed in DIAGNOSIS_REVISION (logs were never
        committed). Text is relativized and whitespace-tidied; the density archives are copied as bytes."""
        def git(*args):
            return subprocess.run(["git", "-C", str(self.pilot), *args], check=True, capture_output=True).stdout

        prefix = "stage2/round2/diag-l5-rxn6966/"
        top = Path(git("rev-parse", "--show-toplevel").decode().strip())
        base = self.pilot.relative_to(top).as_posix() + "/" + prefix
        names = git("ls-tree", "-r", "--full-name", "--name-only", DIAGNOSIS_REVISION, "--", prefix).decode().split()
        if not names or not all(n.startswith(base) for n in names):
            raise ValueError("unexpected diagnosis tree")
        for full in names:
            relative = full[len(base):]
            data = git("show", f"{DIAGNOSIS_REVISION}:{full}")
            target = f"diagnosis-post-hoc/{relative}"
            if relative.endswith(".npz"):
                self.write(target, data)
            else:
                self.text(self.pilot / prefix / relative, target, data)

    def activity(self):
        source = self.pilot / "stage2/round2/remeasure-F/results/activity"
        for path in sorted(source.iterdir()):
            self.text(path, f"activity/{path.name}")
        self.text(self.pilot / "measure/activity-wb97x-589b5c1.json", "first-round-589b5c1/activity-wb97x-589b5c1.json")

    def scan(self):
        problems = []
        for name in self.written:
            data = (self.output / name).read_bytes()
            if name.endswith(".xz"):
                data = lzma.decompress(data)
            text = data.decode(errors="replace")
            for pattern in self.forbid:
                match = pattern.search(text)
                if match:
                    problems.append(f"{name}: {pattern.pattern!r} at {match.start()}")
        if problems:
            raise ValueError("private strings remain:\n" + "\n".join(problems))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pilot", type=Path, required=True,
                        help="benchmarks/results/t1x-dft-pilot-20261201 on branch pilot/dft-t1x-20261201")
    parser.add_argument("--gate", type=Path, required=True,
                        help="stage2/round2/receipts/entry-gate-F of the same directory on pilot/dft-t1x-gate-20261207")
    parser.add_argument("--attempts", type=Path, required=True,
                        help="local copy of ${R}/stage2/round2/remeasure-F/attempts (the four *--20261208a runs)")
    parser.add_argument("--wb97mv", type=Path, required=True,
                        help=f"benchmarks/results/{WB97MV} of a repository checkout (build options, block check)")
    parser.add_argument("--output", type=Path, required=True, help="fresh local destination")
    parser.add_argument("--redact", action="append", default=[], metavar="OLD=NEW",
                        help="replace a private name (for example an instance name) in every published text")
    parser.add_argument("--forbid", action="append", default=[], metavar="TEXT",
                        help="fail if TEXT (case-insensitive) remains in any published file")
    options = parser.parse_args()
    for key in ("pilot", "gate", "attempts", "wb97mv"):
        setattr(options, key, getattr(options, key).resolve())
    options.output = options.output.resolve()
    options.output.mkdir()
    Bundle(options).build()


if __name__ == "__main__":
    main()
