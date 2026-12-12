"""Same-process GENERATIVEQC/GPU4PySCF HF energy+gradient microbenchmarks.

The ``sp8`` case measures tiny-system native-call and warm-plan overhead.  The
``sdf18-direct`` case crosses GENERATIVEQC's current persistent-ERI threshold and thus
also exercises screened direct J/K.  ``he3-sd21-direct`` adds a somewhat larger
direct workload.  The water/def2-SVP cases cover Cartesian and standard real
spherical named-basis semantics.  The first three use artificial Cartesian
bases for which exact common-engine validation exists.

The UHF cases cover both persistent-ERI and screened-direct spin paths.

Run GPU work through the site scheduler, for example::

    srun --partition=main --gres=gpu:5090:1 --nodes=1 --ntasks=1 \
      env CUDA_PATH=/group/software/cuda-12.9.1 \
      PATH=/group/software/cuda-12.9.1/bin:/usr/bin:/bin \
      LD_LIBRARY_PATH=/group/software/cuda-12.9.1/lib64 \
      GENERATIVEQC_LIBRARY=$PWD/build/libgenerativeqc.so.0.1.0 PYTHONPATH=python \
      build/gpu4pyscf-venv/bin/python benchmarks/compare_gpu4pyscf.py
"""

from __future__ import annotations

import argparse
import statistics
import time

from _cases import benchmark_cases
from _support import (
    cuda_accelerator_metadata,
    environment_metadata,
    raw_output_path,
    track_peak_vram,
    vram_summary_fields,
    write_result,
)
from generativeqc import Calculator


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=9)
    cases = benchmark_cases()
    parser.add_argument("--case", choices=cases, default="sp8")
    parser.add_argument(
        "--output",
        type=raw_output_path,
        default=".artifacts/benchmarks/compare_gpu4pyscf.json",
        help="JSON path (default: .artifacts/benchmarks) for raw timings and reproducibility metadata",
    )
    args = parser.parse_args()
    if args.repeats < 1:
        raise ValueError("--repeats must be positive")
    import cupy as cp
    from gpu4pyscf.scf import uhf as gpu_uhf
    from pyscf import gto, scf

    case = cases[args.case]

    calculator = Calculator(
        method=case.method,
        basis=case.generativeqc_basis,
        basis_representation=case.basis_representation,
        device="cuda",
        energy_tolerance=1.0e-12,
        density_tolerance=1.0e-10,
    )
    with (
        track_peak_vram(cupy_module=cp, synchronize=False) as gqc_vram,
        calculator.prepare_batch(
            [case.atoms],
            charges=[case.charge],
            multiplicities=[case.multiplicity],
            warm_start=True,
        ) as batch,
    ):
        start = time.perf_counter()
        generativeqc_result = batch.execute(strict=True)
        generativeqc_cold = time.perf_counter() - start
        gqc_vram.record_native_result(generativeqc_result)
        generativeqc_warm: list[float] = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            generativeqc_result = batch.execute(strict=True)
            generativeqc_warm.append(time.perf_counter() - start)
            gqc_vram.record_native_result(generativeqc_result)

    molecule = gto.M(
        atom=case.atoms,
        unit="Bohr",
        charge=case.charge,
        spin=case.multiplicity - 1,
        cart=case.basis_representation == "cartesian",
        basis=case.pyscf_basis,
        verbose=0,
    )
    gpu4pyscf = (
        gpu_uhf.UHF(molecule) if case.method == "uhf" else scf.RHF(molecule).to_gpu()
    )
    gpu4pyscf.conv_tol = 1.0e-12
    gpu4pyscf.conv_tol_grad = 1.0e-10
    gpu4pyscf.direct_scf_tol = 1.0e-14

    cp.cuda.Stream.null.synchronize()
    with track_peak_vram(cupy_module=cp, synchronize=False) as gpu_vram:
        start = time.perf_counter()
        gpu4pyscf_energy = gpu4pyscf.kernel()
        gpu4pyscf_gradient = gpu4pyscf.nuc_grad_method().kernel()
        cp.cuda.Stream.null.synchronize()
        gpu4pyscf_cold = time.perf_counter() - start

        gpu4pyscf_warm: list[float] = []
        for _ in range(args.repeats):
            density = gpu4pyscf.make_rdm1()
            cp.cuda.Stream.null.synchronize()
            start = time.perf_counter()
            gpu4pyscf_energy = gpu4pyscf.kernel(dm0=density)
            gpu4pyscf_gradient = gpu4pyscf.nuc_grad_method().kernel()
            cp.cuda.Stream.null.synchronize()
            gpu4pyscf_warm.append(time.perf_counter() - start)

    generativeqc_item = generativeqc_result.items[0]
    print(
        f"scope: {case.description}, {case.method.upper()} energy + analytic gradient"
    )
    print(f"GENERATIVEQC energy: {generativeqc_item.energy:.15f} Eh")
    print(f"GPU4PySCF energy: {float(gpu4pyscf_energy):.15f} Eh")
    print(
        f"GENERATIVEQC force z(atom 0): {generativeqc_item.forces[0, 2]:.15f} Eh/bohr"
    )
    print(f"GPU4PySCF force z(atom 0): {-float(gpu4pyscf_gradient[0, 2]):.15f} Eh/bohr")
    print(f"GENERATIVEQC cold plan execution: {generativeqc_cold * 1.0e3:.3f} ms")
    print(
        "GENERATIVEQC warm median/min: "
        f"{statistics.median(generativeqc_warm) * 1.0e3:.3f}/"
        f"{min(generativeqc_warm) * 1.0e3:.3f} ms"
    )
    print(f"GPU4PySCF cold execution: {gpu4pyscf_cold * 1.0e3:.3f} ms")
    print(
        "GPU4PySCF warm median/min: "
        f"{statistics.median(gpu4pyscf_warm) * 1.0e3:.3f}/"
        f"{min(gpu4pyscf_warm) * 1.0e3:.3f} ms"
    )
    print("warning: this microbenchmark is not a realistic basis-set comparison")
    if args.output:
        payload = {
            "schema_version": 1,
            "benchmark": "compare_gpu4pyscf",
            "environment": environment_metadata(
                distributions={
                    "cupy": ("cupy-cuda12x", "cupy"),
                    "gpu4pyscf": ("gpu4pyscf-cuda12x", "gpu4pyscf"),
                    "numpy": ("numpy",),
                    "pyscf": ("pyscf",),
                },
                accelerator=cuda_accelerator_metadata(cp),
            ),
            "workload": {
                "case": args.case,
                "description": case.description,
                "method": case.method,
                "atoms": [
                    {"element": element, "coordinates_bohr": list(coordinates)}
                    for element, coordinates in case.atoms
                ],
                "charge": case.charge,
                "multiplicity": case.multiplicity,
                "basis_representation": case.basis_representation,
                "energy_tolerance": 1.0e-12,
                "density_tolerance": 1.0e-10,
                "direct_scf_tolerance": 1.0e-14,
            },
            "settings": {"repeats": args.repeats},
            "generativeqc": {
                "energy_hartree": generativeqc_item.energy,
                "forces_hartree_per_bohr": generativeqc_item.forces.tolist(),
                "cold_seconds": generativeqc_cold,
                "warm_seconds": generativeqc_warm,
                "warm_median_seconds": statistics.median(generativeqc_warm),
                "warm_minimum_seconds": min(generativeqc_warm),
                **vram_summary_fields(gqc_vram.telemetry),
            },
            "gpu4pyscf": {
                "energy_hartree": float(gpu4pyscf_energy),
                "forces_hartree_per_bohr": (-gpu4pyscf_gradient).get().tolist(),
                "cold_seconds": gpu4pyscf_cold,
                "warm_seconds": gpu4pyscf_warm,
                "warm_median_seconds": statistics.median(gpu4pyscf_warm),
                "warm_minimum_seconds": min(gpu4pyscf_warm),
                **vram_summary_fields(gpu_vram.telemetry),
            },
        }
        destination = write_result(args.output, payload)
        print(f"JSON result: {destination}")


if __name__ == "__main__":
    main()
