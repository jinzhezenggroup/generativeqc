"""Build the compact Transition1x ωB97X H100 publication of the re-measurement on build G.

Build G (GenerativeQC 0f79e8c2f, which contains the #3608 frontier-stability fix) re-timed the measure and
extension blocks on 2026-12-09 (batch 20261209a) under the frozen protocol of the build-F re-measurement
(../t1x-wb97x-h100-20261208/). Nothing is timed here. The run archives are read from local copies and are
not published: this directory keeps the frozen-tool outputs needed to recompute every reported number
(per-stream statistics, estimates, agreement, dataset hours, fallback accounting, memory), the comparison
with the build-F records, receipts and the identity of every run archive.

Before writing, the tool checks against the run archives that
  * the frozen `dataset_estimate` of the records and of the published per-stream statistics both reproduce
    each published estimate, including the combined 108-stream estimate;
  * the frozen `engine_agreement` of the records reproduces each published agreement file;
  * the frozen analyzers and the sampling manifest are byte-identical to the build-F publication's copies,
    which this directory cites instead of repeating;
  * the record IDs of every arm, role, block and level equal those of the build-F publication.
Absolute run paths are replaced by `${R}` (the qz campaign root), `${PILOT}`, `${ATTEMPTS}` or `${LOCAL}`
(a local analysis directory). Run with an interpreter that has NumPy.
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
import sys
import tarfile
import tempfile

MAX_BYTES = 128 * 1024  # stay below the repository's large-evidence review threshold
XZ = 9 | lzma.PRESET_EXTREME
BATCH = "20261209a"
F_BATCH = "20261208a"
BUILD_G = {
    "revision": "0f79e8c2f80a186ba1d2b0f636bfad522f964796",
    "library_sha256": "129a8425b0e60a2470e7c9ae3af9dafdd29a90f327d0588af1b152f9ea81c6f6",
    "native_source_identity": "e802b23aa6fd89850887f16cc6a6d15eba1621eaf8aa94f55bf95364b9e56a25",
    "worker_sha256": "75930d71ef69cc03e081812f8f733f42d6114d24a24f1ec5e563e522febb44a2",
}
MANIFEST_SHA = "de892a63c93977dfbff1095d31bfa58e0f5c4715aafcf866bd2377d0d249dddf"
G_CONFIG_SHA = "38468ddd9ec1565cb794a6dc78ab215d4c5b16c3968bde9b42dceffbf17da65a"
F_PUBLICATION = "t1x-wb97x-h100-20261208"
WB97MV = "t1x-wb97mv-h100-20261203"
# name: (block, level, output directory, timed steps in the archive set)
RUNS = {
    "measure-l3": ("measure", 3, "l3", ("measure", "startup-empty", "startup-warm", "threads-1", "threads-8")),
    "measure-l5": ("measure", 5, "l5", ("measure", "startup-empty", "startup-warm")),
    "extension-l3": ("extension", 3, "extension/l3", ("extension",)),
    "extension-l5": ("extension", 5, "extension/l5", ("extension",)),
}
ANALYSES = {  # published name: file in the frozen analysis output directory
    "check": "check.json",
    "stream_analyze": "stream_analyze.json",
    "estimate": "estimate.json",
    "engine_agreement": "engine_agreement.json",
    "device_memory": "device_memory.json",
    "startup_analyze": "startup_analyze.json",
    "dataset_hours": "dataset_hours.json",
    "label_comparison": "label_comparison.json.xz",
    "route_counters": "routes.json",
    "compare_runs": "compare_runs.json",
}
FROZEN_STREAM_TOOLS = (
    "stream_analyze.py",
    "preliminary_estimate.py",
    "engine_agreement.py",
    "memory_peaks.py",
    "startup_analyze.py",
    "dataset_hours.py",
    "compare_runs.py",
    "fallback_accounting.py",
    "run_streams.py",
    "dft_stream.py",
    "bse_inputs.py",
    "ks_execution_readback.py",
)
G_TOOLS = (  # (pilot path relative to remeasure-G, published name)
    ("analyze-remeasure-G.sh", "analyze-remeasure-G.sh"),
    ("reduce-remeasure-G.py", "reduce-remeasure-G.py"),
    ("scripts/run-remeasure-G.sh", "run-remeasure-G.sh"),
    ("scripts/compare-G-vs-F.py", "compare-G-vs-F.py"),
    ("frozen-SHA256SUMS", "frozen-SHA256SUMS"),
)
SADDLE = "t1x:C3H3NO3/rxn6966:201"
ARMS = ("gqc-df", "gpu4pyscf-df", "gqc-direct", "gpu4pyscf-direct")
# Character classes keep this file from matching its own patterns.
FORBIDDEN = (
    r"/inspir[e]/",
    r"/User[s]/",
    r"/privat[e]/",
    r"/hom[e]/",
    r"czx[s]\d",
    r"[a-z0-9._-]+[@][a-z0-9-]+\.[a-z.]+",
    r"https?://\S*(noteboo[k]|prox[y]|jupyte[r])",
    r"beare[r]",
    r"toke[n]",
    r"cooki[e]",
    r"/tmp/claud[e]-",
    r"created.?b[y]",
    r"creato[r]",
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def identity(data):
    return {"bytes": len(data), "sha256": sha(data)}


def plain(value, *, compact=False):
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":")) if compact else json.dumps(value, indent=1)
    return (text + ("" if compact else "\n")).encode()


def close(a, b, rel=1e-12):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k], rel) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(close(x, y, rel) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return abs(a - b) <= rel * max(1.0, abs(a), abs(b))
    return a == b


def module(name, path):
    spec = spec_from_file_location(name, path)
    loaded = module_from_spec(spec)
    sys.modules[name] = loaded
    spec.loader.exec_module(loaded)
    return loaded


class Bundle:
    def __init__(self, options):
        self.pilot, self.attempts = options.pilot, options.attempts
        self.g = self.pilot / "stage2/round2/remeasure-G"
        self.output = options.output
        self.wb97mv = options.wb97mv
        self.f_pub = self.wb97mv.parent / F_PUBLICATION
        self.redact = [item.split("=", 1) for item in options.redact]
        self.forbid = [re.compile(p, re.I) for p in (*FORBIDDEN, *map(re.escape, options.forbid))]
        context = (self.attempts / f"measure-l3--{BATCH}/job-context.txt").read_text()
        match = re.search(r"(/inspir[e]/\S+)/stage2/round2/remeasure-G/run-remeasure-G\.sh", context)
        if not match or not match[1].endswith("dft-t1x-20261201"):
            raise ValueError("cannot read the campaign root from the measure-l3 job context")
        self.qz_root = match[1]
        self.locals = sorted(
            {str(self.pilot): "${PILOT}", str(self.attempts): "${ATTEMPTS}"}.items(), key=lambda kv: -len(kv[0])
        )
        sys.path.insert(0, str(self.pilot / "stream"))
        self.frozen = module("stream_analyze", self.pilot / "stream/stream_analyze.py")
        self.agreement = module("engine_agreement", self.pilot / "stream/engine_agreement.py")
        self.fallback = module("fallback_accounting", self.pilot / "stream/fallback_accounting.py")
        self.routes = module("final_route_report", self.pilot / "stage2/round2/notebook-prep/final-route-report.py")
        raw = lzma.decompress((self.pilot / "manifest-v3.json.xz").read_bytes())
        if sha(raw) != MANIFEST_SHA:
            raise ValueError("manifest-v3.json.xz is not the registered manifest")
        self.manifest = json.loads(raw)
        self.tmp = Path(tempfile.mkdtemp(prefix="t1x-wb97x-h100-g-"))
        self.archives, self.originals, self.summary, self.written = [], [], {}, []

    # -- output -------------------------------------------------------------------------------
    def write(self, name, data):
        if len(data) > MAX_BYTES:
            raise ValueError(f"{name}: {len(data)} bytes exceeds {MAX_BYTES}")
        path = self.output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            handle.write(data)
        self.written.append(name)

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
                return marker + text[len(prefix) :]
        raise ValueError(f"{path}: outside the named inputs")

    def relocate(self, path, data, name, *, tidy=False):
        text = self.relative(data.decode())
        if path.suffix == ".sh":  # a pinned campaign root becomes a required variable
            text = re.sub(r"^(\s*)R=\$\{R\}$", r"\1R=${R:?Set R to the absolute qz campaign root}", text, flags=re.M)
        if tidy and text:  # the repository's whitespace hooks: no trailing blanks, one final newline
            text = "\n".join(line.rstrip() for line in text.splitlines()).rstrip("\n") + "\n"
        updated = text.encode()
        if updated != data and name is not None:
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

    # -- run archives (read, identified, not published) -----------------------------------------
    def extract(self, name, step):
        archive = self.attempts / f"{name}--{BATCH}/{step}-records.tar.gz"
        self.archives.append(
            {"run": name, "step": step, "path": self.source(archive), **identity(archive.read_bytes())}
        )
        extract = self.tmp / "runs" / name
        extract.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive) as tar:
            tar.extractall(extract, filter="data")
        return extract / step

    # -- computations through the frozen tools -----------------------------------------------
    def manifest_for(self, block):
        """The frozen fallback accounting reads the block named `measure`; point it at `block`."""
        blocks = dict(self.manifest["blocks"])
        blocks["combined"] = blocks["measure"] + blocks["extension"]
        blocks["measure"] = blocks[block]
        return {**self.manifest, "blocks": blocks}

    def gates_caps(self, level):
        stream = self.pilot / "stream"
        return tuple(
            json.loads((stream / f"{kind}-measure-wb97x-l{level}-589b5c1.json").read_text())
            for kind in ("gates", "caps")
        )

    def untraced_classification(self, root, cohort):
        rows = []
        for directory in sorted(root.glob("*--gqc-df")):
            for row in self.routes.read_worker_run(directory, BUILD_G, cohort):
                if row["observed"]:
                    stream = json.loads((directory / "summary.json").read_text())["stream"]
                    rows.append(
                        {
                            "stream": stream,
                            "id": row["id"],
                            "role": row["role"],
                            "fallback": row["engaged"]["df_exact_erf_fallback"],
                        }
                    )
        return {
            "schema": "t1x-dft-route-classification/1",
            "source": "untraced-worker-record",
            "field": "ks_execution_readback.execution_observation(require_shared_gate=True)"
            ".engaged.df_exact_erf_fallback",
            "structures": rows,
        }

    def accounting(self, level, root, manifest, classification, label, inputs):
        gates, caps = self.gates_caps(level)
        arms = self.fallback.load_measure(root, manifest, gates)
        out = Path(tempfile.mkdtemp(dir=self.tmp))
        report = self.fallback.account("0f79e8c", level, Path(label), classification, manifest, caps, out, arms)
        report["inputs"] = inputs
        return report

    def from_per_stream(self, analyses, block):
        """The frozen dataset_estimate applied to the published per-stream statistics."""
        reports = {arm: {"per_stream": {}} for arm in ARMS}
        for analysis in analyses:
            for arm in ARMS:
                reports[arm]["per_stream"].update(analysis["arms"][arm]["per_stream"])
        return self.frozen.dataset_estimate(reports, self.manifest_for(block), block)

    def from_records(self, root, block):
        arms = self.frozen.load(root)
        return self.frozen.dataset_estimate(
            {a: self.frozen.arm_report(s) for a, s in arms.items()}, self.manifest_for(block), block
        )

    # -- assembly -----------------------------------------------------------------------------
    def build(self):
        here = Path(__file__).resolve().parent.parent
        for name in ("README.md", "prepare.sh", "tools/prepare_bundle.py"):
            self.write(name, (here / name).read_bytes())
        (self.output / "prepare.sh").chmod(0o755)
        self.text(
            self.pilot / "stage2/round2-design/ADDENDUM23-remeasure-on-G.md", "protocol/ADDENDUM23-remeasure-on-G.md"
        )
        self.build_receipts()
        self.config_items()
        self.tools()
        analysis = self.g / "results/analysis"
        roots, published_streams = {}, {}
        for name, (block, level, dirname, steps) in RUNS.items():
            for step in steps:
                root = self.extract(name, step)
                if step == block:
                    roots[name] = root
            published = {}
            # The integrity check must have passed: outputs of a DESCRIPTIVE=1 analysis after a failed check
            # are marked CHECK-FAILED and are never published. analysis.exit is not required to be 0,
            # because an unclassified route readback (S5) makes it nonzero without failing the check.
            check = json.loads((analysis / name / "check.json").read_text())
            if check.get("pass") is not True or check.get("problems") or any((analysis / name).glob("*CHECK-FAILED*")):
                raise ValueError(f"{name}: the integrity check did not pass")
            for key, filename in ANALYSES.items():
                path = analysis / name / filename
                if path.is_file():
                    updates = None
                    if key == "stream_analyze" and block != "measure":
                        updates = self.estimate_update(block, analysis / name / "estimate.json")
                    published[key] = self.json_xz(path, f"{dirname}/{key}.json.xz", updates=updates)
            published_streams[name] = published["stream_analyze"]
            for recomputed in (
                self.from_records(roots[name], block),
                self.from_per_stream([published["stream_analyze"]], block),
            ):
                if not close(recomputed, published["estimate"]):
                    raise ValueError(f"{name}: the estimate is not reproduced")
            self.check_agreement(roots[name], level, published["engine_agreement"], name)
            manifest = self.manifest_for(block)
            classification = self.untraced_classification(roots[name], name)
            report = self.accounting(
                level,
                roots[name],
                manifest,
                classification,
                f"RUN/{block}",
                {
                    "manifest": f"../{F_PUBLICATION}/tools/manifest-v3.json.xz"
                    + ("" if block == "measure" else f" (block {block})"),
                    "gates": f"../{F_PUBLICATION}/protocol/gates-measure-wb97x-l{level}-589b5c1.json",
                    "caps": f"../{F_PUBLICATION}/protocol/caps-measure-wb97x-l{level}-589b5c1.json",
                    "classification": classification["source"] + ": " + classification["field"],
                },
            )
            if not close(
                report["ratios"]["all_production"],
                {k: v for k, v in published["estimate"]["ratios"].items() if k.startswith("gqc-df_")},
            ):
                raise ValueError(f"{name}: accounting baseline differs from the published estimate")
            self.xz(f"{dirname}/fallback_accounting.json.xz", report)
            self.receipts(name, block, steps)
            self.summarize(dirname, published, report)
            self.compare_with_f(name, block, level, roots[name])
        for level in (3, 5):
            self.combined(level, roots, analysis, published_streams)
        self.same_records_as_f(roots)
        self.restart_evidence(roots)
        self.prelaunch(roots)
        for name in ("activity-wb97x-remeasure-G.json", "session-activity-dft-t1x.md"):
            self.text(self.g / "results/activity" / name, f"activity/{name}")
        self.write("summary.json", plain(self.summary))
        self.write(
            "provenance.json",
            plain(
                {
                    "schema": "t1x-wb97x-g-provenance/1",
                    "note": "The run archives below hold every per-configuration record. They are not published "
                    "here; the pilot directory keeps them under stage2/round2/remeasure-G/results/attempts/.",
                    "run_archives": self.archives,
                    "relativized_originals": self.originals,
                }
            ),
        )
        self.scan()
        lines = [f"{sha((self.output / name).read_bytes())}  {name}" for name in sorted(self.written)]
        self.write("sha256.txt", ("\n".join(lines) + "\n").encode())

    def estimate_update(self, block, estimate_path):
        """The frozen stream_analyze.main writes `dataset_estimate` only for block `measure`. For the
        extension block the same function's output is estimate.json (preliminary_estimate.py); copy it
        under the same key, so every block is read through one path. It is checked against the records
        and against the per-stream statistics before it is written."""
        return {
            "dataset_estimate": json.loads(estimate_path.read_text()),
            "dataset_estimate_source": "estimate.json.xz of this directory: preliminary_estimate.py, "
            f"the frozen stream_analyze.dataset_estimate applied to block '{block}'; added at publication",
        }

    def check_agreement(self, root, level, published, name):
        caps = self.gates_caps(level)[1]["caps"]
        recomputed = self.agreement.agreement(self.frozen.load(root), caps)
        if recomputed != published["treatments"]:
            raise ValueError(f"{name}: records do not reproduce the published engine agreement")

    @staticmethod
    def agreement_summary(treatments):
        return {
            jk: {
                "n": t["n"],
                "energy_max_abs": t["energy_max_abs"],
                "force_component_max_abs": t["force_component_max_abs"],
                "exceedances": t["exceedances"]["ids"],
            }
            for jk, t in treatments.items()
        }

    def summarize(self, dirname, published, report):
        estimate = published["estimate"]
        out = {
            "ratios": {k: {"value": v["value"], "ci95": v["ci95"]} for k, v in estimate["ratios"].items()},
            "ratios_source": f"{dirname}/estimate.json.xz $.ratios",
            "labels_per_gpu_hour_steady": {arm: estimate["arms"][arm]["labels_per_gpu_hour_steady"] for arm in ARMS},
            "chains": {arm: published["stream_analyze"]["arms"][arm]["chain"] for arm in ARMS},
            "chains_source": f"{dirname}/stream_analyze.json.xz $.arms.*.chain",
            "engine_agreement": self.agreement_summary(published["engine_agreement"]["treatments"]),
            "engine_agreement_source": f"{dirname}/engine_agreement.json.xz $.treatments",
            "device_memory_max_of_both_mib": {
                arm: published["device_memory"]["arms"][arm]["max_of_both_mib"] for arm in ARMS
            },
            "df_exact_lr_fallback_production": report["production_routes"],
            "df_exact_lr_fallback_ids": sorted(
                i for v in report["fallback_production_ids_by_stream"].values() for i in v
            ),
            "df_after_paired_fallback_removal_post_hoc": {
                k: {"value": v["value"], "ci95": v["ci95"]} for k, v in report["ratios"]["after_paired_removal"].items()
            },
            "fallback_source": f"{dirname}/fallback_accounting.json.xz",
        }
        if "dataset_hours" in published:
            out["dataset_hours_warm_cache"] = {
                arm: row["dataset_gpu_hours"] for arm, row in published["dataset_hours"]["arms"].items()
            }
            out["dataset_hours_source"] = f"{dirname}/dataset_hours.json.xz $.arms.*.dataset_gpu_hours"
        self.summary[dirname] = out

    def combined(self, level, roots, analysis, published_streams):
        """The secondary 108-stream estimate: recomputed from the records and from the two blocks'
        published per-stream statistics, then written."""
        dirname = f"combined-108/l{level}"
        source = analysis / f"combined-l{level}"
        links = self.tmp / f"combined-l{level}"
        links.mkdir()
        for name in (f"measure-l{level}", f"extension-l{level}"):
            for directory in roots[name].iterdir():
                if directory.is_dir():
                    (links / directory.name).symlink_to(directory)
        estimate = json.loads((source / "estimate.json").read_text())
        for recomputed in (
            self.from_records(links, "combined"),
            self.from_per_stream(
                [published_streams[f"measure-l{level}"], published_streams[f"extension-l{level}"]], "combined"
            ),
        ):
            if not close(recomputed, estimate):
                raise ValueError(f"{dirname}: the combined estimate is not reproduced")
        self.json_xz(source / "estimate.json", f"{dirname}/estimate.json.xz")
        caps = self.gates_caps(level)[1]["caps"]
        treatments = self.agreement.agreement(self.frozen.load(links), caps)
        self.summary[dirname] = {
            "ratios": {k: {"value": v["value"], "ci95": v["ci95"]} for k, v in estimate["ratios"].items()},
            "ratios_source": f"{dirname}/estimate.json.xz $.ratios",
            "streams_per_bin": estimate["streams_per_bin"],
            "engine_agreement": self.agreement_summary(treatments),
            "engine_agreement_source": "frozen engine_agreement.agreement over both blocks; the per-block files "
            f"are l{level}/ and extension/l{level}/",
        }

    def compare_with_f(self, name, block, level, root):
        """G versus F per record, through compare-G-vs-F.py, from the F run archive in the pilot."""
        archive = self.pilot / f"stage2/round2/remeasure-F/results/attempts/{name}--{F_BATCH}/{block}-records.tar.gz"
        extract = self.tmp / "runs-F" / name
        extract.mkdir(parents=True)
        with tarfile.open(archive) as tar:
            tar.extractall(extract, filter="data")
        tool = module("compare_g_vs_f", self.g / "scripts/compare-G-vs-F.py")
        out = self.tmp / f"compare-{name}.json"
        argv, sys.argv = sys.argv, ["compare-G-vs-F.py", str(extract / block), str(root), name, str(out)]
        try:
            tool.main()
        finally:
            sys.argv = argv
        value = json.loads(out.read_text())
        value["inputs"] = {
            "F": {"path": self.source(archive), **identity(archive.read_bytes())},
            "G": next(a for a in self.archives if a["run"] == name and a["step"] == block),
        }
        self.xz(f"comparison-with-F/{name}.json.xz", value)
        self.summary.setdefault("comparison_with_F", {})[name] = {
            arm: {
                "records": r["records"],
                "records_by_role": r["records_by_role"],
                "max_abs_dE": r["max_abs_dE"],
                "max_abs_dF": r["max_abs_dF"],
                "outside_sets": r["outside_sets"],
                "status_differences": len(r["status_differences"]),
                "set1_energy_over_cap": [[x["id"], x["role"]] for x in r["set1_energy_over_cap"]],
                "set2_iteration_or_fock_change": [[x["id"], x["role"]] for x in r["set2_iteration_or_fock_change"]],
            }
            for arm, r in value["arms"].items()
        }

    def same_records_as_f(self, roots):
        """Do the G records hold the same IDs, per arm, role, block and level, as the build-F publication?"""
        from importlib import import_module

        sys.path.insert(0, str(self.wb97mv.parents[2]))
        load_record = import_module("tools.generativeqc_validation.record").load_record
        theirs = lzma.decompress((self.f_pub / "tools/manifest-v3.json.xz").read_bytes())
        result = {"manifest_sha256": {"this": MANIFEST_SHA, F_PUBLICATION: sha(theirs)}, "runs": {}}
        for name, (block, _level, dirname, _steps) in RUNS.items():
            mine = defaultdict(set)
            for path in roots[name].glob("*--*/records.jsonl"):
                stream, arm = path.parent.name.split("--")
                for line in path.read_text().splitlines():
                    row = json.loads(line)
                    mine[(arm, row["role"])].add((stream, row["id"]))
            record = load_record(self.f_pub / dirname / f"records/{block}.json.xz")
            other = defaultdict(set)
            for entry in record["streams"]:
                stream, arm = entry["name"].split("--")
                for row in entry["records"]:
                    other[(arm, row["role"])].add((stream, row["id"]))
            result["runs"][name] = {
                f"{arm}/{role}": {"this": len(mine[(arm, role)]), F_PUBLICATION: len(other.get((arm, role), ()))}
                for arm, role in sorted(mine)
            }
            result["runs"][name]["identical"] = dict(mine) == dict(other)
        result["identical"] = sha(theirs) == MANIFEST_SHA and all(r["identical"] for r in result["runs"].values())
        if not result["identical"]:
            raise ValueError("the G records do not hold the build-F IDs")
        self.summary["same_records_as_F"] = result

    def prelaunch(self, roots):
        """The 42-call qualification comparison and the saddle check on the G snapshot, with GPU4PySCF energies
        of the saddle configuration from this measurement's own records at levels 3 and 5."""
        source = self.g / "prelaunch"
        for name in ("PRELAUNCH.md", "requal-G-vs-F.txt", "saddle-check-vs-fix.tsv"):
            self.text(source / name, f"prelaunch/{name}")
        rows = []
        for path in sorted((source / "saddle-check").glob("*.json")):
            g = json.loads(path.read_text())
            sel = g.get("execution_selection") or {}
            row = {
                "id": g["id"],
                "jk": g["jk"],
                "level": g["level"],
                "status": g["status"],
                "energy": g["energy"],
                "iterations": g["iterations"],
                "fock_builds": g.get("fock_builds"),
                "frontier_outcome": sel.get("frontier_outcome"),
                "frontier_restarts": sel.get("frontier_restarts"),
                "frontier_probe_energies": sel.get("frontier_probe_energies"),
                "frontier_discarded_iterations": sel.get("frontier_discarded_iterations"),
                "source": {"file": path.name, **identity(path.read_bytes())},
            }
            name = f"measure-l{g['level']}"
            if g["id"] == SADDLE and name in roots:
                for directory in roots[name].glob(f"*--gpu4pyscf-{g['jk']}"):
                    for line in (directory / "records.jsonl").read_text().splitlines():
                        record = json.loads(line)
                        if record["id"] == SADDLE and record["role"] == "production":
                            row["gpu4pyscf_energy_this_measurement"] = record["energy"]
                            row["minus_gpu4pyscf"] = g["energy"] - record["energy"]
            rows.append(row)
        self.xz("prelaunch/saddle-check-summary.json.xz", {"schema": "t1x-g-saddle-check/2", "rows": rows})
        self.summary["prelaunch_saddle_check"] = rows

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
        for filename in (
            "job-context.txt",
            "barrier.txt",
            "frozen-check.txt",
            "inputs-check.json",
            "snapshot-native-readback.json",
        ):
            if (source / filename).is_file():
                self.text(source / filename, f"{target}/{filename}")
        self.write(f"{target}/steps.tsv", self.steps(source, ("job", "build-identity", *steps)))

    def build_receipts(self):
        nb5 = self.g / "prelaunch/nb5-build"
        for name, target in (
            ("build-remeasure-on-G.json", "build.json"),
            ("campaign-config-remeasure-on-G.json", "campaign-config.json"),
            ("reference-environment-remeasure-on-G.json", "reference-environment.json"),
            ("toolchain-remeasure-on-G.txt", "toolchain.txt"),
            ("aot-audit-remeasure-on-G.json", "aot-audit.json"),
            ("source-remeasure-on-G.json", "source.json"),
        ):
            self.text(nb5 / name, f"build/{target}")
        config = json.loads((self.output / "build/campaign-config.json").read_bytes())
        if (
            sha((nb5 / "campaign-config-remeasure-on-G.json").read_bytes()) != G_CONFIG_SHA
            or config["library_sha256"] != BUILD_G["library_sha256"]
        ):
            raise ValueError("unexpected campaign configuration for build G")

    def config_items(self):
        """Build G's configure options against build F's (read from the F publication's build.json),
        and the AOT audit."""

        def configure(build):
            stage = next(stage for stage in build["stages"] if stage.get("name") == "configure")
            return [a for a in stage["argv"] if a.startswith("-D")]

        def strip(option):
            key, _, value = option.partition("=")
            if "/" in value and ";" not in value:
                value = "<path>/" + value.rstrip("/").rsplit("/", 1)[-1]
            return f"{key}={value}"

        build = json.loads((self.output / "build/build.json").read_bytes())
        f_build = json.loads((self.f_pub / "build/build.json").read_bytes())
        same_as_f = [strip(o) for o in configure(build)] == [strip(o) for o in configure(f_build)]
        if not same_as_f:
            raise ValueError("build G's configure options differ from build F's")
        audit = json.loads((self.output / "build/aot-audit.json").read_bytes())["primary"]
        required = [a["driver_ptx_jit_required"] for a in (*audit["artifacts"], *audit["native_artifacts"])]
        if any(required) or build["aot_audit"] != "PASS":
            raise ValueError("build G AOT audit is not the recorded PASS without driver JIT")
        lines = [
            "# Build G configuration",
            "",
            f"Build G is GenerativeQC `{BUILD_G['revision']}`. The configure options in [build.json](build.json)",
            f"equal build F's (`../../{F_PUBLICATION}/build/build.json`) once local paths are reduced to the tool",
            f"name; `../../{F_PUBLICATION}/build/config-items.md` lists them. The AOT audit",
            f"([aot-audit.json](aot-audit.json)) returned `{build['aot_audit']}` for `sm_90`, and no artifact",
            "requires driver PTX JIT.",
            "",
        ]
        self.write("build/config-items.md", "\n".join(lines).encode())

    def tools(self):
        """Publish build G's own scripts; the frozen analyzers and the manifest are cited from the build-F
        publication after checking that they are byte-identical."""
        for name in FROZEN_STREAM_TOOLS:
            data = self.relocate(
                self.pilot / "stream" / name, (self.pilot / "stream" / name).read_bytes(), None, tidy=True
            )
            if data != (self.f_pub / "tools/stream" / name).read_bytes():
                raise ValueError(f"tools/stream/{name} differs from the build-F publication")
        if (self.pilot / "manifest-v3.json.xz").read_bytes() != (self.f_pub / "tools/manifest-v3.json.xz").read_bytes():
            raise ValueError("the sampling manifest differs from the build-F publication")
        for path, name in (
            ("stage2/round2/notebook-prep/final-route-report.py", "final-route-report.py"),
            ("stage2/round2/remeasure-F/verify-block-inputs.py", "verify-block-inputs.py"),
        ):
            if (self.pilot / path).read_bytes() != (self.f_pub / "tools/remeasure" / name).read_bytes():
                raise ValueError(f"{path} differs from the build-F publication's tools/remeasure/{name}")
        for path, name in G_TOOLS:
            self.text(self.g / path, f"tools/{name}")

    def restart_evidence(self, roots):
        """Every GenerativeQC record whose Fock-build count differs from its SCF iteration count, with the
        number of records checked, and every record of the saddle configuration. A restart of PR #3608 adds the
        discarded iterations to the Fock builds; the GPU4PySCF records carry no Fock-build count."""
        evidence, saddle = {}, []
        for name, (_block, level, _dirname, _steps) in RUNS.items():
            runs = evidence.setdefault(name, {})
            for path in sorted(roots[name].glob("*--*/records.jsonl")):
                arm = path.parent.name.split("--")[1]
                row = runs.setdefault(
                    arm, {"records": 0, "fock_builds_differ_from_iterations": [], "post_scf_fock_builds_nonzero": []}
                )
                for line in path.read_text().splitlines():
                    record = json.loads(line)
                    row["records"] += 1
                    keep = {k: record.get(k) for k in ("id", "role", "energy", "iterations", "fock_builds")}
                    if arm.startswith("gqc-") and record["fock_builds"] != record["iterations"]:
                        row["fock_builds_differ_from_iterations"].append(keep)
                    if arm.startswith("gqc-") and record.get("post_scf_fock_builds") != 0:
                        row["post_scf_fock_builds_nonzero"].append(
                            {**keep, "post_scf": record.get("post_scf_fock_builds")}
                        )
                    if record["id"] == SADDLE and name.startswith("measure"):
                        saddle.append({"level": level, "arm": arm, **keep})
            if any(not runs[arm]["records"] for arm in ARMS):
                raise ValueError(f"{name}: an arm has no records")
        self.summary["restart_evidence"] = {
            "source": "the run archives of provenance.json (measure and extension steps)",
            "runs": evidence,
            "saddle_configuration": sorted(saddle, key=lambda r: (r["level"], r["role"], ARMS.index(r["arm"]))),
        }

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
    parser.add_argument(
        "--pilot",
        type=Path,
        required=True,
        help="benchmarks/results/t1x-dft-pilot-20261201 on branch pilot/dft-t1x-20261201",
    )
    parser.add_argument(
        "--attempts",
        type=Path,
        required=True,
        help="local copy of ${R}/stage2/round2/remeasure-G/attempts (the four *--20261209a runs)",
    )
    parser.add_argument(
        "--wb97mv",
        type=Path,
        required=True,
        help=f"benchmarks/results/{WB97MV} of a repository checkout; its sibling {F_PUBLICATION} supplies "
        "build F's options, records, analyzers and manifest",
    )
    parser.add_argument("--output", type=Path, required=True, help="fresh local destination")
    parser.add_argument(
        "--redact",
        action="append",
        default=[],
        metavar="OLD=NEW",
        help="replace a private name (for example an instance name) in every published text",
    )
    parser.add_argument(
        "--forbid",
        action="append",
        default=[],
        metavar="TEXT",
        help="fail if TEXT (case-insensitive) remains in any published file",
    )
    options = parser.parse_args()
    for key in ("pilot", "attempts", "wb97mv"):
        setattr(options, key, getattr(options, key).resolve())
    options.output = options.output.resolve()
    options.output.mkdir()
    Bundle(options).build()


if __name__ == "__main__":
    main()
