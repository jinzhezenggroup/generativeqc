"""Build the pinned GenerativeQC source on one H100 with the #3181 flags (build only).

Adapted from benchmarks/results/rmd17-pilot-20261129/build-scripts/run_task_measure_v2.py
(042126b5f). Differences: the stationary force AOT profiles are b3lyp_rks and
wb97mv_rks, the preflight only imports both engines, and no science stage is
started. Science runs reuse this verified build read-only through
campaign-config.json.

Usage (inside the qz H100 image): python -u build_task.py
"""

import ctypes
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import time
from pathlib import Path
from types import FrameType, ModuleType

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"
PROFILES = ["b3lyp_rks", "wb97mv_rks"]
BASE = Path(
    "/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06"
)
PYTHON = BASE / "env/bin/python"
REFERENCE_PYTHON = PYTHON
BIN = PYTHON.parent
CUDA = Path("/opt/generativeqc-reuse/cuda-12.9")
CACHE = BASE / "cache/sccache"
LAUNCHER = BIN / "sccache"
PROVIDER = BASE / "env/lib/python3.11/site-packages/scipy_openblas32/lib"
REF_SITE = BASE.parent / "20261030-h100-production-15ab-2241/reference-site"
ARCH = "90"


def sha(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(name: str, value: dict) -> None:
    (ROOT / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


CHILD = None


def stop(signum: int, frame: FrameType | None) -> None:
    raise SystemExit(128 + signum)


def terminate(child: subprocess.Popen | None) -> None:
    if child is not None and child.poll() is None:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()


def main() -> int:
    global CHILD
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    (ROOT / "claim").mkdir()
    os.environ.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PATH=f"{PYTHON.parent}:{BIN}:{CUDA}/bin:/usr/bin:/bin",
        LD_LIBRARY_PATH=f"{PROVIDER}:{CUDA}/lib64:{CUDA}/targets/x86_64-linux/lib",
        PYTHONPATH=f"{SOURCE}:{SOURCE}/python",
        SCCACHE_DIR=str(CACHE),
        SCCACHE_SERVER_UDS=os.environ["SCCACHE_SERVER_UDS"],
        SCCACHE_IDLE_TIMEOUT="1200",
        NVCC_CCBIN="/usr/bin/g++-12",
    )
    contract = json.loads((ROOT / "source.json").read_text())
    for name, expected in contract["task_files"].items():
        if sha(ROOT / name) != expected:
            raise ValueError("staged task input differs: " + name)
    identity = module("identity_owner", SOURCE / "tools/generate_build_identity.py")
    native_id = identity._source_identity(
        SOURCE,
        identity._inventory(SOURCE, SOURCE / "cmake/GenerativeQCSourceIdentity.json"),
    )
    if native_id != contract["native_source_identity"]:
        raise ValueError("staged native identity differs")
    version = subprocess.check_output(
        [LAUNCHER, "--version"], text=True, timeout=20
    ).strip()
    if version != "sccache 0.16.0":
        raise ValueError(version)
    preflight = (
        "import sys, cupy, numpy\n"
        "kind = sys.argv[1]\n"
        "if kind == 'gpu4pyscf':\n"
        "    import gpu4pyscf, pyscf\n"
        "    from pyscf import gto\n"
        "    mol = gto.M(atom='O 0 0 0; H 0 0 1.8; H 1.7 0 -0.5', unit='Bohr', basis='6-31g*', cart=False, verbose=0)\n"
        "    assert mol.nao_nr() == 18, mol.nao_nr()\n"
        "print('PREFLIGHT_OK', kind)\n"
    )
    reference_site_libs = ":".join(
        str(REF_SITE / p) for p in ("cutensor/lib", "gpu4pyscf/lib", "gpu4pyscf/lib/deps/lib")
    )
    for kind, extra in (
        ("gqc", {"PYTHONPATH": f"{SOURCE}:{SOURCE}/python"}),
        ("gpu4pyscf", {"PYTHONPATH": f"{REF_SITE}:{SOURCE}:{SOURCE}/python",
                       "LD_LIBRARY_PATH": f"{reference_site_libs}:{PROVIDER}:{CUDA}/lib64"}),
    ):
        print(subprocess.check_output(
            [PYTHON, "-c", preflight, kind], env={**os.environ, **extra}, text=True,
            timeout=300, stderr=subprocess.STDOUT).strip(), flush=True)
    (ROOT / "build-receipts").mkdir()
    receipt = {
        "status": "RUNNING",
        "source": contract,
        "native_source_identity": native_id,
        "cache_version": version,
        "profiles": PROFILES,
        "stages": [],
    }
    pci = subprocess.check_output(
        [
            PYTHON,
            "-c",
            "import cupy as cp; print(cp.cuda.runtime.deviceGetPCIBusId(0))",
        ],
        text=True,
        timeout=60,
    ).strip()
    device = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            pci,
            "--query-gpu=name,uuid,compute_cap,driver_version,power.limit",
            "--format=csv,noheader",
        ],
        text=True,
        timeout=30,
    ).strip()
    if len(device.splitlines()) != 1 or "H100 80GB" not in device:
        raise ValueError("expected one allocated target GPU: " + device)
    receipt["device"] = device
    receipt["pci_bus_id"] = pci
    receipt["hostname"] = os.uname().nodename
    receipt["affinity"] = sorted(os.sched_getaffinity(0))
    receipt["scheduler"] = {
        k: os.environ.get(k)
        for k in (
            "SLURM_JOB_ID",
            "SLURM_JOB_NODELIST",
            "CUDA_VISIBLE_DEVICES",
            "GQC_QZ_INSTANCE_NAME",
            "GQC_QZ_PROJECT",
        )
    }
    save("build-receipts/build.json", receipt)
    server = subprocess.Popen(
        [LAUNCHER],
        env={**os.environ, "SCCACHE_START_SERVER": "1", "SCCACHE_NO_DAEMON": "1"},
        stdout=(ROOT / "build-receipts/cache-server.log").open("x"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    def run(argv: list, name: str, timeout: int) -> None:
        global CHILD
        row = {"name": name, "argv": list(map(str, argv)), "status": "RUNNING"}
        receipt["stages"].append(row)
        save("build-receipts/build.json", receipt)
        print("START", name, flush=True)
        tick = time.monotonic()
        with (ROOT / "build-receipts" / (name + ".log")).open("x") as log:
            CHILD = subprocess.Popen(
                row["argv"],
                cwd=SOURCE,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                code = CHILD.wait(timeout=timeout)
            finally:
                terminate(CHILD)
                CHILD = None
        row.update(
            status="PASS" if code == 0 else "FAIL",
            returncode=code,
            seconds=time.monotonic() - tick,
        )
        save("build-receipts/build.json", receipt)
        print("END", name, code, flush=True)
        if code:
            raise RuntimeError(name + " failed")

    try:
        for _ in range(100):
            if Path(os.environ["SCCACHE_SERVER_UDS"]).exists():
                break
            if server.poll() is not None:
                raise RuntimeError("compiler cache server exited")
            time.sleep(0.1)
        run([LAUNCHER, "--show-stats"], "cache-before", 30)
        configure = [
            PYTHON,
            "-m",
            "cmake",
            "-S",
            SOURCE,
            "-B",
            ROOT / "build",
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_CXX_COMPILER=/usr/bin/g++-12",
            f"-DCMAKE_CUDA_COMPILER={CUDA}/bin/nvcc",
            "-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12",
            f"-DCMAKE_CXX_COMPILER_LAUNCHER={LAUNCHER}",
            f"-DCMAKE_CUDA_COMPILER_LAUNCHER={LAUNCHER}",
            f"-DPython3_EXECUTABLE={PYTHON}",
            f"-DOpenBLAS_DIR={PROVIDER}/cmake/openblas",
            "-DGENERATIVEQC_CPU_LINALG_PROVIDER=openblas",
            f"-DCMAKE_CUDA_ARCHITECTURES={ARCH}",
            f"-DGENERATIVEQC_CUDA_ARCHITECTURES={ARCH}",
            "-DGENERATIVEQC_ENABLE_CUDA=ON",
            "-DGENERATIVEQC_ENABLE_AOT_SHELLS=ON",
            "-DGENERATIVEQC_AOT_PROFILE=portable_cuda",
            "-DGENERATIVEQC_ENABLE_STATIONARY_FORCE_AOT=ON",
            "-DGENERATIVEQC_ENABLE_NATIVE_STATIONARY_CUDA=ON",
            "-DGENERATIVEQC_STATIONARY_AOT_PROFILES=" + ";".join(PROFILES),
            "-DGENERATIVEQC_ENABLE_STATIONARY_CPU_FORCE_AOT=OFF",
            "-DGENERATIVEQC_BUILD_TESTS=OFF",
            "-DGENERATIVEQC_BUILD_CLI=OFF",
            "-DGENERATIVEQC_CUDA_DIRECT_DEVICE_LINK=ON",
            "-DGENERATIVEQC_CUDA_COMPILE_JOBS=4",
            "-DGENERATIVEQC_AOT_COMPILE_JOBS=4",
            "-DGENERATIVEQC_AOT_SHARDS=8",
        ]
        run(configure, "configure", 1200)
        listed = subprocess.check_output(
            [PYTHON, "-m", "ninja", "-C", ROOT / "build", "-t", "targets", "all"],
            text=True,
            timeout=120,
        )
        available = {line.split(":")[0].strip() for line in listed.splitlines()}
        bundle = "generativeqc_stationary_force_manifest"
        if bundle not in available:
            raise ValueError("stationary force bundle target is missing")
        receipt["stationary_bundle_target"] = bundle
        targets = ["generativeqc", bundle]
        commands = subprocess.check_output(
            [PYTHON, "-m", "ninja", "-C", ROOT / "build", "-t", "commands", *targets],
            text=True,
            timeout=120,
        )
        (ROOT / "build-receipts/compiler-commands.txt").write_text(commands)
        compiles = [
            line
            for line in commands.splitlines()
            if " -c " in line and ("g++-12" in line or "/nvcc" in line)
        ]
        if not compiles or any(str(LAUNCHER) not in line for line in compiles):
            raise ValueError("uncached compiler invocation")
        run(
            [PYTHON, "-m", "ninja", "-C", ROOT / "build", "-j8", *targets],
            "build",
            9000,
        )
        library = ctypes.CDLL(str(ROOT / "build/libgenerativeqc.so"))
        library.generativeqc_get_source_identity.restype = ctypes.c_char_p
        if library.generativeqc_get_source_identity().decode() != native_id:
            raise ValueError("built native source identity differs")
        audit = [
            PYTHON,
            SOURCE / "tools/audit_stationary_aot_package.py",
            "--directory",
            ROOT / "build",
            "--architecture",
            "sm_" + ARCH,
            "--native-library",
            ROOT / "build/libgenerativeqc.so",
            "--require-native-cubin",
            "--output",
            ROOT / "build-receipts/aot-audit.json",
        ]
        for profile in PROFILES:
            audit += ["--profile", profile]
        try:
            run(audit, "aot-audit", 600)
            receipt["aot_audit"] = "PASS"
        except RuntimeError as error:
            receipt["aot_audit"] = f"FAILED: {error}"
        receipt.update(
            status="BUILD_PASS_SCIENCE_NOT_RUN",
            library_sha256=sha(ROOT / "build/libgenerativeqc.so"),
        )
        save("build-receipts/build.json", receipt)
        run([LAUNCHER, "--show-stats"], "cache-after", 30)
    except BaseException as error:
        receipt.update(status="FAILED", error=repr(error))
        raise
    finally:
        save("build-receipts/build.json", receipt)
        terminate(CHILD)
        terminate(server)
    env = {
        "PYTHONPATH": f"{SOURCE}:{SOURCE}/python",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "SCCACHE_DIR": str(CACHE),
        "PATH": os.environ["PATH"],
    }
    reference_libs = ":".join(
        str(REF_SITE / p)
        for p in ("cutensor/lib", "gpu4pyscf/lib", "gpu4pyscf/lib/deps/lib")
    )
    arms = {
        "gqc": {
            "GENERATIVEQC_LIBRARY": str(ROOT / "build/libgenerativeqc.so"),
            "GENERATIVEQC_PROFILE": "off",
            "LD_LIBRARY_PATH": f"{ROOT}/build:{PROVIDER}:{CUDA}/lib64:{CUDA}/targets/x86_64-linux/lib",
        },
        "gpu4pyscf": {
            "PYTHONPATH": f"{REF_SITE}:{SOURCE}:{SOURCE}/python",
            "LD_LIBRARY_PATH": f"{reference_libs}:{PROVIDER}:{CUDA}/lib64:{CUDA}/targets/x86_64-linux/lib",
        },
    }
    config = {
        "schema": "generativeqc.t1x-dft-pilot-config.v1",
        "source": str(SOURCE),
        "source_revision": contract["revision"],
        "native_source_identity": native_id,
        "library_sha256": receipt["library_sha256"],
        "profiles": PROFILES,
        "pci": pci,
        "interpreters": {"gqc": str(PYTHON), "gpu4pyscf": str(REFERENCE_PYTHON)},
        "environment": env,
        "arm_environment": arms,
        "qz_instance_name": os.environ.get("GQC_QZ_INSTANCE_NAME"),
    }
    save("campaign-config.json", config)
    probe = 'import importlib.metadata as m,json; print(json.dumps({d.metadata["Name"]:d.version for d in m.distributions() if d.metadata["Name"].lower() in ("numpy","cupy-cuda12x","gpu4pyscf-cuda12x","pyscf","dftd4","scipy-openblas32")}))'
    save(
        "package-versions.json",
        {
            arm: json.loads(
                subprocess.check_output(
                    [config["interpreters"][arm], "-c", probe],
                    env={**os.environ, **env, **arms[arm]},
                    text=True,
                )
            )
            for arm in arms
        },
    )
    expected = {
        "pyscf": "2.14.0",
        "gpu4pyscf": "1.9.0",
        "cupy": "13.4.1",
        "numpy": "2.2.6",
    }
    check = (
        "import cupy, gpu4pyscf, json, numpy, pyscf; "
        "print(json.dumps({p.__name__: p.__version__ for p in (cupy, gpu4pyscf, numpy, pyscf)}))"
    )
    actual = json.loads(
        subprocess.check_output(
            [REFERENCE_PYTHON, "-c", check],
            env={**os.environ, **env, **arms["gpu4pyscf"]},
            timeout=60,
            text=True,
        ).splitlines()[-1]
    )
    if actual != expected:
        raise ValueError(f"reference environment differs: {actual}")
    save("task-exit.json", {"returncode": 0, "stage": "build"})
    print("BUILD_COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
