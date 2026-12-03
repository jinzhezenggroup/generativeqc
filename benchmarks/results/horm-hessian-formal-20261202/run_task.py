"""HORM Hessian formal rerun (one H100 Job): build the pinned GenerativeQC archive, gate, interleaved measurement.

The protocol is frozen in PROTOCOL.md before submission. Summary:
- B3LYP/6-31G* spherical, Direct FP64, Treutler level 3, explicit ResourceBudget device lease (64 GiB, grid 32,
  integral 16) for GenerativeQC; GPU4PySCF 1.9.3 (headline) and 1.9.0 (continuity) with matched settings.
- Every process runs the same ordered list: 946 (first call, cold), 946 (warm), 15 frozen speed-set samples.
- Three fresh processes per arm, rotated as a Latin square so no arm always runs first.
- Gate after the first GenerativeQC process: every call must succeed and agree with the stored GPU4PySCF 1.9.0
  reference within 1e-5 Eh/bohr^2; otherwise the measurement stops (status GATE_FAILED).
Every stage writes under ROOT/stages/<name>/ and is recorded in ROOT/task-receipt.json.
"""

import hashlib
import json
import os
import signal
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"
GQC_DIR = Path("/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC")
BASE = GQC_DIR / "h100-portability/20261027-fd06"
PYTHON = BASE / "env/bin/python"
CUDA = Path("/opt/generativeqc-reuse/cuda-12.9")
CACHE = BASE / "cache/sccache"
LAUNCHER = BASE / "env/bin/sccache"
PROVIDER = BASE / "env/lib/python3.11/site-packages/scipy_openblas32/lib"
SITES = {
    "g4p193": GQC_DIR / "dft-t1x-20261201/g4p-latest-20261202/site",
    "g4p190": GQC_DIR / "h100-portability/20261030-h100-production-15ab-2241/reference-site",
}
GATE_G4P = GQC_DIR / "horm-hessian-master-20261129/stages/g4p190-b3lyp-direct-matched"
GATE_PREV = GQC_DIR / "horm-hessian-dev-20261129/runs/horm29-mm/mm-r1"
PROFILES = ["b3lyp_rks", "pbe0_rks"]
ARCH = "90"
INPUTS = ROOT / "inputs"
SAMPLES = f"{INPUTS}/tuning-ts1x.npz,{INPUTS}/speed-ts1x.npz"
SPEED15 = "36160,13661,15585,12819,17773,13400,36298,24151,6836,14529,37370,29472,47464,10055,6482"
IDS = "946,946," + SPEED15
ORDERS = [("gqc", "g4p193", "g4p190"), ("g4p193", "g4p190", "gqc"), ("g4p190", "gqc", "g4p193")]
PROCESS_TIMEOUT_S = 1800
GATE_G4P_TOL = 1e-5
receipt = {"schema": "horm-hessian-formal-rerun.v1", "stages": [], "started": time.time()}


def save():
    (ROOT / "task-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def claim():
    try:
        fd = os.open(ROOT / "claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        print("CLAIMED_ELSEWHERE", flush=True)
        return False
    os.write(fd, json.dumps({k: os.environ.get(k) for k in ("GQC_QZ_JOB_NAME", "GQC_QZ_PROJECT")}
                            | {"host": os.uname().nodename, "time": time.time()}).encode())
    os.close(fd)
    return True


def gpu_apps():
    return subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()


def run(name, argv, timeout, env=None, cwd=SOURCE):
    row = {"name": name, "argv": [str(x) for x in argv], "status": "RUNNING", "start": time.time(),
           "gpu_apps_before": gpu_apps()}
    receipt["stages"].append(row)
    save()
    print("START", name, flush=True)
    with (ROOT / "logs" / f"{name}.txt").open("x") as log:
        p = subprocess.Popen(row["argv"], cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
                             env={**os.environ, **(env or {})}, start_new_session=True)
        try:
            code = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGTERM)
            time.sleep(10)
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
            code = "TIMEOUT"
    row.update(status="PASS" if code == 0 else "FAIL", returncode=code, seconds=time.time() - row["start"])
    save()
    print("END", name, code, flush=True)
    return code == 0


def records(out, event):
    path = Path(out) / "records.jsonl"
    if not path.exists():
        return []
    return [r for r in map(json.loads, path.read_text().splitlines()) if r.get("event") == event]


def last_ok(out, event):
    return {r["id"]: r for r in records(out, event) if r.get("status") == "ok"}


def max_delta(out_a, rows_a, out_b, rows_b):
    deltas = {}
    for sid, ra in rows_a.items():
        rb = rows_b.get(sid)
        if rb is None:
            continue
        ha = np.load(Path(out_a) / f"H-{sid}-call{ra['call_index']}.npy")
        hb = np.load(Path(out_b) / f"H-{sid}-call{rb['call_index']}.npy")
        deltas[sid] = float(np.abs(ha - hb).max())
    return deltas


def main():
    if not claim():
        return 0
    (ROOT / "logs").mkdir()
    (ROOT / "stages").mkdir()
    receipt["scheduler"] = {k: os.environ.get(k) for k in ("GQC_QZ_JOB_NAME", "GQC_QZ_PROJECT", "CUDA_VISIBLE_DEVICES")}
    receipt["hostname"] = os.uname().nodename
    receipt["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,pci.bus_id,driver_version,memory.total",
                                            "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    receipt["cpu_model"] = next((l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                                 if l.startswith("model name")), None)
    receipt["task_files_sha256"] = {p: sha(ROOT / p) for p in ("run_task.py", "gqc_hessian.py", "g4p_hessian.py", "PROTOCOL.md")}
    save()
    sampler = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,memory.used,utilization.gpu",
                                "--format=csv,noheader,nounits", "-lms", "250"],
                               stdout=(ROOT / "gpu-samples.csv").open("x"), stderr=subprocess.DEVNULL, start_new_session=True)
    base_env = {"PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "8",
                "OPENBLAS_NUM_THREADS": "8", "SCCACHE_DIR": str(CACHE),
                "PATH": f"{PYTHON.parent}:{CUDA}/bin:/usr/bin:/bin"}
    try:
        # ---- build -------------------------------------------------------------------------
        sock = Path(f"/tmp/gqc-formal-sccache-{os.getpid()}.sock")
        build_env = {**base_env, "PYTHONPATH": f"{SOURCE}:{SOURCE}/python", "SCCACHE_SERVER_UDS": str(sock)}
        inventory = ROOT / "hessian-inventory.json"
        ok = run("inventory", [PYTHON, "tools/complete_hessian_aot_inventory.py",
                               "--inventory", "manifests/hessian_aot_development.json",
                               "--families", "overlap", "kinetic", "nuclear_attraction", "eri", "three_center_eri", "coulomb_metric",
                               "--max-angular", "2", "--max-auxiliary-angular", "3", "--integral-schedule", "factorized",
                               "--radials", "full_range", "--output", inventory], 600, build_env)
        server = subprocess.Popen([LAUNCHER], env={**os.environ, **build_env, "SCCACHE_START_SERVER": "1", "SCCACHE_NO_DAEMON": "1"},
                                  stdout=(ROOT / "logs/sccache-server.txt").open("x"), stderr=subprocess.STDOUT, start_new_session=True)
        for _ in range(100):
            if sock.exists():
                break
            time.sleep(0.1)
        run("cache-before", [LAUNCHER, "--show-stats"], 60, build_env)
        configure = [PYTHON, "-m", "cmake", "-S", SOURCE, "-B", ROOT / "build", "-G", "Ninja",
                     "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CXX_COMPILER=/usr/bin/g++-12",
                     f"-DCMAKE_CUDA_COMPILER={CUDA}/bin/nvcc", "-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12",
                     f"-DCMAKE_CXX_COMPILER_LAUNCHER={LAUNCHER}", f"-DCMAKE_CUDA_COMPILER_LAUNCHER={LAUNCHER}",
                     f"-DPython3_EXECUTABLE={PYTHON}", f"-DOpenBLAS_DIR={PROVIDER}/cmake/openblas",
                     "-DGENERATIVEQC_CPU_LINALG_PROVIDER=openblas", f"-DCMAKE_CUDA_ARCHITECTURES={ARCH}",
                     f"-DGENERATIVEQC_CUDA_ARCHITECTURES={ARCH}", "-DGENERATIVEQC_ENABLE_CUDA=ON",
                     "-DGENERATIVEQC_ENABLE_AOT_SHELLS=ON", "-DGENERATIVEQC_AOT_PROFILE=portable_cuda",
                     "-DGENERATIVEQC_ENABLE_STATIONARY_FORCE_AOT=ON", "-DGENERATIVEQC_ENABLE_NATIVE_STATIONARY_CUDA=ON",
                     "-DGENERATIVEQC_STATIONARY_AOT_PROFILES=" + ";".join(PROFILES),
                     "-DGENERATIVEQC_ENABLE_HESSIAN_AOT_LEAVES=ON", f"-DGENERATIVEQC_HESSIAN_AOT_INVENTORY={inventory}",
                     "-DGENERATIVEQC_ENABLE_STATIONARY_CPU_FORCE_AOT=OFF", "-DGENERATIVEQC_BUILD_TESTS=OFF",
                     "-DGENERATIVEQC_BUILD_CLI=OFF", "-DGENERATIVEQC_CUDA_DIRECT_DEVICE_LINK=ON",
                     "-DGENERATIVEQC_CUDA_COMPILE_JOBS=4", "-DGENERATIVEQC_AOT_COMPILE_JOBS=4", "-DGENERATIVEQC_AOT_SHARDS=8"]
        ok = ok and run("configure", configure, 1800, build_env)
        targets = ["generativeqc"]
        if ok:
            listing = subprocess.run([str(PYTHON), "-m", "ninja", "-C", str(ROOT / "build"), "-t", "targets", "all"],
                                     capture_output=True, text=True, env={**os.environ, **build_env}).stdout
            known = {line.split(":", 1)[0] for line in listing.splitlines()}
            if "generativeqc_stationary_force_manifest" in known:
                targets.append("generativeqc_stationary_force_manifest")
            else:
                targets += [f"generativeqc_stationary_{p}{s}_manifest" for p in PROFILES for s in ("", "_spd")]
            receipt["build_targets"] = targets
            receipt["missing_targets"] = [t for t in targets if t not in known]
            ok = not receipt["missing_targets"]
        ok = ok and run("build", [PYTHON, "-m", "ninja", "-C", ROOT / "build", "-j18", *targets], 4 * 3600, build_env)
        run("cache-after", [LAUNCHER, "--show-stats"], 60, build_env)
        server.terminate()
        if not ok:
            receipt["status"] = "BUILD_FAILED"
            return 1
        lib = ROOT / "build/libgenerativeqc.so"
        receipt["library_sha256"] = sha(lib)
        receipt["build_cache_vars"] = [l for l in (ROOT / "build/CMakeCache.txt").read_text().splitlines()
                                       if l.startswith(("GENERATIVEQC_", "CMAKE_CUDA_ARCH", "CMAKE_BUILD_TYPE"))]
        save()
        # ---- measurement ----------------------------------------------------------------------
        cuda_libs = f"{CUDA}/lib64:{CUDA}/targets/x86_64-linux/lib"
        envs = {"gqc": {**base_env, "PYTHONPATH": f"{SOURCE}/python:{SOURCE}", "GENERATIVEQC_LIBRARY": str(lib),
                        "GENERATIVEQC_PROFILE": "off", "LD_LIBRARY_PATH": f"{ROOT}/build:{PROVIDER}:{cuda_libs}"}}
        for tag, site in SITES.items():
            libs = ":".join(str(site / p) for p in ("cutensor/lib", "gpu4pyscf/lib", "gpu4pyscf/lib/deps/lib"))
            envs[tag] = {**base_env, "PYTHONPATH": str(site), "LD_LIBRARY_PATH": f"{libs}:{PROVIDER}:{cuda_libs}",
                         "CUPY_CACHE_DIR": str(ROOT / f"cupy-cache-{tag}")}
        basis = INPUTS / "6-31gs-pyscf270.json"
        aux = INPUTS / "cc-pvdz-jkfit-pyscf270.json"

        def argv(tag, out):
            if tag == "gqc":
                return [PYTHON, "-u", ROOT / "gqc_hessian.py", "--samples", SAMPLES, "--ids", IDS, "--method", "b3lyp-rks",
                        "--mode", "direct", "--basis", basis, "--aux", aux, "--grid-gib", "32", "--integral-gib", "16",
                        "--device-gib", "64", "--out", out]
            return [PYTHON, "-u", ROOT / "g4p_hessian.py", "--samples", SAMPLES, "--ids", IDS, "--xc", "b3lyp",
                    "--mode", "direct", "--settings", "matched", "--no-grad", "--out", out]

        for rep, order in enumerate(ORDERS, 1):
            for tag in order:
                out = ROOT / f"stages/{tag}-r{rep}"
                run(f"{tag}-r{rep}", argv(tag, out), PROCESS_TIMEOUT_S, envs[tag], cwd=ROOT)
                if tag == "gqc" and "gate" not in receipt:
                    rows = records(out, "hessian")
                    ok_rows = last_ok(out, "hessian")
                    gate = {"stage": f"{tag}-r{rep}", "calls": len(rows),
                            "ok_calls": sum(r.get("status") == "ok" for r in rows),
                            "delta_vs_g4p190_20261129": max_delta(out, ok_rows, GATE_G4P, last_ok(GATE_G4P, "run"))
                            if GATE_G4P.exists() else "reference missing",
                            "delta_vs_campaign29": max_delta(out, ok_rows, GATE_PREV, last_ok(GATE_PREV, "hessian"))
                            if GATE_PREV.exists() else "reference missing"}
                    g4p = gate["delta_vs_g4p190_20261129"]
                    gate["pass"] = (len(rows) == len(IDS.split(",")) and gate["ok_calls"] == len(rows)
                                    and isinstance(g4p, dict) and len(g4p) == 16 and max(g4p.values()) <= GATE_G4P_TOL)
                    receipt["gate"] = gate
                    save()
                    if not gate["pass"]:
                        receipt["status"] = "GATE_FAILED"
                        return 1
        receipt["status"] = "STAGES_COMPLETE"
        return 0
    finally:
        sampler.terminate()
        receipt["finished"] = time.time()
        save()


if __name__ == "__main__":
    raise SystemExit(main())
