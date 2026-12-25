"""Python-free runtime contracts; all GPU identities/evidence here are synthetic."""

from __future__ import annotations

import copy
import ctypes
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

CLI = Path(sys.argv.pop(1)).resolve()
PROBE = Path(sys.argv.pop(1)).resolve()
PROFILE_PROBE = Path(sys.argv.pop(1)).resolve()
SOURCE = Path(__file__).resolve().parents[2]
INCREMENTAL_SELECTORS = (
    "GENERATIVEQC_KS_INCREMENTAL_DIRECT_JK",
    "GENERATIVEQC_PBE0_INCREMENTAL_DIRECT_JK",
)
KS_INVENTORY_METHODS = ("lda-rks", "lda-uks", "pbe-rks", "pbe-uks")
CPU_KS_INVENTORY_METHODS = (*KS_INVENTORY_METHODS, "pbe0-rks", "pbe0-uks")
# Independent PySCF 2.14 level-3 Treutler-Ahlrichs/NWChem grid, no density
# pruning: 9808 points per H. v4 stores a level and zero angular placeholders,
# so multiplying the descriptor fields does not count its pruned grid points.
DEFAULT_H2_GRID_POINTS = 2 * 9808


def canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value: object) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def cli_library_path() -> Path:
    """Resolve libgenerativeqc.so next to a build-tree CLI or under an installed prefix."""
    for candidate in (
        CLI.parent / "libgenerativeqc.so",
        CLI.parent.parent / "lib" / "libgenerativeqc.so",
        CLI.parent.parent / "lib64" / "libgenerativeqc.so",
    ):
        if candidate.is_file():
            return candidate
    return CLI.parent / "libgenerativeqc.so"


class RuntimeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="gqc-native-runtime-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.env = {
            **{
                name: value
                for name, value in os.environ.items()
                if not name.startswith(INCREMENTAL_SELECTORS)
            },
            "PATH": str(self.root / "no-interpreters"),
            "GENERATIVEQC_PROFILE_CACHE": str(self.root / "cache"),
            "GENERATIVEQC_PROFILE": "off",
        }
        self.env.pop("GQC_TEST_CAPTURE_SCF", None)

    def cli(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(CLI), *arguments],
            env=self.env,
            text=True,
            capture_output=True,
            check=False,
            timeout=30,
        )

    def resources(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        return self.cli(
            "resources",
            str(SOURCE / "tests/data/h2_bohr.xyz"),
            "--units",
            "bohr",
            *arguments,
        )

    def test_cpu_host_lease_cannot_ignore_explicit_cosx_provider(self) -> None:
        result = self.cli(
            "run",
            str(SOURCE / "tests/data/h2_bohr.xyz"),
            "--units",
            "bohr",
            "--method",
            "pbe0-rks",
            "--backend",
            "cpu",
            "--host-bytes",
            "1000000000",
            "--exchange-provider",
            "cosx-v1",
            "--json",
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn(
            "--exchange-provider cosx-v1 requires a named CUDA KS", result.stderr
        )

    def test_builtin_basis_aliases_share_cli_topology_identity(self) -> None:
        for alias, name in (("STO_3G", "sto-3g"), ("6-31G(d,p)", "6-31g**")):
            with self.subTest(alias=alias):
                aliased = self.resources("--basis", alias)
                canonical = self.resources("--basis", name)
                self.assertEqual(aliased.returncode, 0, aliased.stderr)
                self.assertEqual(canonical.returncode, 0, canonical.stderr)
                self.assertEqual(
                    json.loads(aliased.stdout)["topology_identity"],
                    json.loads(canonical.stdout)["topology_identity"],
                )

    def test_builtin_basis_list_matches_shared_pack(self) -> None:
        pack = json.loads((SOURCE / "data/basis_pack.json").read_text(encoding="utf-8"))
        result = self.cli("basis", "list", "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), sorted(pack["bases"]))

    def test_named_ks_aliases_reuse_complete_programs(self) -> None:
        molecule = SOURCE / "tests/data/h2_bohr.xyz"
        for alias, canonical in (
            ("lda-rks", "lda_xc_pw-rks"),
            ("pbe-d4-rks", "pbe-d4(bj-eeq-atm)-rks"),
            ("wb97m-v", "wb97m-v-rks"),
            ("r2scan-3c", "r2scan-3c-rks"),
        ):
            with self.subTest(alias=alias):
                energies = []
                for selector in (alias, canonical):
                    result = self.cli(
                        "run",
                        str(molecule),
                        "--units",
                        "bohr",
                        "--backend",
                        "cpu",
                        "--method",
                        selector,
                        "--json",
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    result = json.loads(result.stdout)
                    energies.append(result["energy_hartree"])
                self.assertAlmostEqual(*energies, delta=2e-11)

    def test_packed_cpu_ks_force_and_preparation_refusals(self) -> None:
        if os.environ.get("GENERATIVEQC_TEST_CPU_FORCE_AOT") == "0":
            self.skipTest("this build explicitly omits linked CPU analytic forces")
        molecule = self.root / "heh.xyz"
        molecule.write_text(
            "2\nAsymmetric geometry in Bohr\nHe .03 -.02 .01\nH .15 .13 1.5\n"
        )
        base = (
            "run",
            str(molecule),
            "--units",
            "bohr",
            "--method",
            "b3lyp-d3(bj)-uks",
            "--multiplicity",
            "2",
            "--representation",
            "spherical",
            "--grid-level",
            "0",
            "--energy-tolerance",
            "1e-12",
            "--density-tolerance",
            "1e-10",
            "--json",
        )
        flags = ("--cpu-packed-eri-budget-bytes", "48")
        trace = self.root / "packed-force.jsonl"
        self.env["GENERATIVEQC_DF_PROGRESS_TRACE"] = str(trace)
        force = self.cli(*base, *flags, "--forces")
        self.env.pop("GENERATIVEQC_DF_PROGRESS_TRACE")
        ordinary = self.cli(*base, "--forces")
        self.assertEqual(force.returncode, 0, force.stderr)
        self.assertEqual(ordinary.returncode, 0, ordinary.stderr)
        events = [json.loads(line) for line in trace.read_text().splitlines()]
        self.assertEqual(
            [
                event["value"]
                for event in events
                if event.get("key") == "packed_eri_retained_bytes"
            ],
            [48],
        )
        packed, dense = json.loads(force.stdout), json.loads(ordinary.stdout)
        self.assertAlmostEqual(
            packed["energy_hartree"], dense["energy_hartree"], delta=2e-10
        )
        actual = packed["forces_hartree_per_bohr"]
        for actual_row, dense_row in zip(
            actual, dense["forces_hartree_per_bohr"], strict=True
        ):
            for value, expected in zip(actual_row, dense_row, strict=True):
                self.assertAlmostEqual(value, expected, delta=2e-8)
        for changed, message in (
            (
                ("--cpu-packed-eri-budget-bytes", "47"),
                "packed spherical ERI capacity exceeded",
            ),
            (
                (*flags, "--representation", "cartesian"),
                "real spherical s/p/d/f/g basis",
            ),
            ((*flags, "--density-fitting", "cpu"), "linked direct FP64 CPU KS"),
            ((*flags, "--backend", "cuda"), "linked direct FP64 CPU KS"),
            ((*flags, "--max-iterations", "1"), "converge"),
        ):
            refused = self.cli(*base, *changed, "--forces")
            self.assertNotEqual(refused.returncode, 0)
            self.assertEqual(refused.stdout, "")
            self.assertIn(message, refused.stderr)
        refused = self.cli(*base, *flags, "--method", "wb97m-v-uks", "--forces")
        self.assertEqual(refused.returncode, 2)
        self.assertEqual(refused.stdout, "")
        self.assertIn("linked direct FP64 CPU KS", refused.stderr)

    def test_cpu_ks_force_resource_plan_matches_run(self) -> None:
        if os.environ.get("GENERATIVEQC_TEST_CPU_FORCE_AOT") == "0":
            self.skipTest("this build explicitly omits linked CPU analytic forces")
        molecule = self.root / "heh.xyz"
        molecule.write_text("2\nBohr\nHe .03 -.02 .01\nH .15 .13 1.5\n")
        trace = self.root / "admission.jsonl"
        self.env["GENERATIVEQC_DF_PROGRESS_TRACE"] = str(trace)
        for method, spin, provider in (
            ("pbe0-rks", ("--charge", "1"), ()),
            ("pbe-d4(bj-eeq-atm)-rks", ("--charge", "1"), ()),
            ("pbe-d3(bj)-rks", ("--charge", "1"), ()),
            ("pbe0-d3(bj)-rks", ("--charge", "1"), ()),
            ("pbe0-d4(bj-eeq-atm)-rks", ("--charge", "1"), ()),
            ("pbe0-d4(bj-eeq-atm)-uks", ("--multiplicity", "2"), ()),
            ("b3lyp-d4(bj-eeq-atm)-rks", ("--charge", "1"), ()),
            ("b3lyp-d4(bj-eeq-atm)-uks", ("--multiplicity", "2"), ()),
            ("b3lypg-d4(bj-eeq-atm)-rks", ("--charge", "1"), ()),
            (
                "b3lyp-d3(bj)-uks",
                ("--multiplicity", "2"),
                (
                    "--representation",
                    "spherical",
                    "--cpu-packed-eri-budget-bytes",
                    "48",
                ),
            ),
        ):
            with self.subTest(method=method):
                common = (
                    str(molecule),
                    "--units",
                    "bohr",
                    "--method",
                    method,
                    "--grid-level",
                    "0",
                    *spin,
                    *provider,
                )
                force_plan = self.cli("resources", *common, "--forces")
                energy_plan = self.cli("resources", *common)
                self.assertEqual(force_plan.returncode, 0, force_plan.stderr)
                self.assertEqual(energy_plan.returncode, 0, energy_plan.stderr)
                self.assertFalse(trace.exists())
                plan, energy = (
                    json.loads(force_plan.stdout),
                    json.loads(energy_plan.stdout),
                )
                self.assertEqual(plan["property"], "forces")
                peak = plan["peak_bytes"]["host"]
                self.assertGreater(peak, energy["peak_bytes"]["host"])
                self.assertEqual(
                    plan["item_inventory"]["provider"],
                    energy["item_inventory"]["provider"],
                )
                if "-d3(" in method or "-d4(" in method:
                    self.assertEqual(
                        plan["correction_inventory"], energy["correction_inventory"]
                    )
                if provider:
                    self.assertEqual(plan["packed_eri_inventory"]["retained_bytes"], 48)
                    fleet = self.cli(
                        "resources",
                        *common,
                        "--forces",
                        "--batch",
                        "3",
                        "--cpu-packed-eri-budget-bytes",
                        "144",
                    )
                    self.assertEqual(fleet.returncode, 0, fleet.stderr)
                    inventory = json.loads(fleet.stdout)
                    self.assertEqual(
                        inventory["packed_eri_inventory"]["retained_bytes"], 144
                    )
                    self.assertEqual(
                        inventory["item_inventory"], plan["item_inventory"]
                    )
                    short_fleet = self.cli(
                        "resources",
                        *common,
                        "--forces",
                        "--batch",
                        "3",
                        "--cpu-packed-eri-budget-bytes",
                        "143",
                    )
                    self.assertEqual(short_fleet.returncode, 2, short_fleet.stderr)
                    self.assertEqual(
                        json.loads(short_fleet.stdout)["status"], "infeasible"
                    )
                for host, reserve, feasible in (
                    (peak - 1, 0, False),
                    (peak, 1, False),
                    (peak + 1, 1, True),
                ):
                    limits = (
                        "--host-bytes",
                        str(host),
                        "--host-reserve-bytes",
                        str(reserve),
                    )
                    planned = self.cli("resources", *common, "--forces", *limits)
                    self.assertEqual(planned.returncode, 0 if feasible else 2)
                    inventory = json.loads(planned.stdout)
                    self.assertEqual(
                        inventory["status"], "feasible" if feasible else "infeasible"
                    )
                    self.assertEqual(inventory["peak_bytes"]["host"], peak)
                    self.assertEqual(inventory["limits"]["host"], host - reserve)
                    self.assertFalse(trace.exists())
                    if feasible:
                        continue
                    refused = self.cli("run", *common, "--forces", *limits, "--json")
                    self.assertNotEqual(refused.returncode, 0)
                    self.assertEqual(refused.stdout, "")
                    self.assertIn(
                        "allocation inventory exceeds host budget", refused.stderr
                    )
                    self.assertFalse(trace.exists())
                limits = ("--host-bytes", str(peak + 1), "--host-reserve-bytes", "1")
                bounded = self.cli("run", *common, "--forces", *limits, "--json")
                ordinary = self.cli("run", *common, "--forces", "--json")
                self.assertEqual(bounded.returncode, 0, bounded.stderr)
                self.assertEqual(ordinary.returncode, 0, ordinary.stderr)
                result = json.loads(bounded.stdout)
                self.assertEqual(
                    result.pop("resource_admission"),
                    {
                        "modeled_host_peak_bytes": peak,
                        "effective_host_limit_bytes": peak,
                        "owner": "native-direct-cpu-ks-host-lease-v1",
                    },
                )
                self.assertEqual(result, json.loads(ordinary.stdout))
                self.assertTrue(trace.exists())
                trace.unlink()
                unrelated_guess = self.cli(
                    "run",
                    *common,
                    "--forces",
                    *limits,
                    "--initial-guess",
                    "huckel",
                    "--json",
                )
                self.assertNotEqual(unrelated_guess.returncode, 0)
                self.assertEqual(unrelated_guess.stdout, "")
                self.assertIn(
                    "initial-guess inventory requires"
                    if method.endswith("-uks")
                    else "allocation inventory exceeds host budget",
                    unrelated_guess.stderr,
                )
                self.assertFalse(trace.exists())

    def test_direct_cpu_ks_run_enforces_native_host_lease(self) -> None:
        """The CLI quote and native lease agree for registered and named KS."""
        fixture = self.root / "heh-lease.xyz"
        fixture.write_text("2\nBohr\nHe .03 -.02 .01\nH .15 .13 1.5\n")
        force_available = os.environ.get("GENERATIVEQC_TEST_CPU_FORCE_AOT") != "0"
        cases = [((), ())]
        if force_available:
            cases.extend([((), ("--forces",)), (("--grid-level", "0"), ("--forces",))])
        for method in KS_INVENTORY_METHODS:
            spin = (
                ("--charge", "1") if method.endswith("rks") else ("--multiplicity", "2")
            )
            for grid, properties in cases:
                with self.subTest(method=method, grid=grid, properties=properties):
                    flags = (
                        str(fixture),
                        "--units",
                        "bohr",
                        "--method",
                        method,
                        *spin,
                        *grid,
                        *properties,
                    )
                    quoted = self.cli("resources", *flags)
                    self.assertEqual(quoted.returncode, 0, quoted.stderr)
                    peak = json.loads(quoted.stdout)["peak_bytes"]["host"]
                    short_plan = self.cli(
                        "resources", *flags, "--host-bytes", str(peak - 1)
                    )
                    self.assertEqual(short_plan.returncode, 2, short_plan.stderr)
                    self.assertEqual(
                        json.loads(short_plan.stdout)["status"], "infeasible"
                    )
                    short = self.cli(
                        "run", *flags, "--host-bytes", str(peak - 1), "--json"
                    )
                    self.assertNotEqual(short.returncode, 0)
                    self.assertEqual(short.stdout, "")
                    self.assertIn(
                        "allocation inventory exceeds host budget", short.stderr
                    )
                    leased = self.cli(
                        "run", *flags, "--host-bytes", str(peak), "--json"
                    )
                    ordinary = self.cli("run", *flags, "--json")
                    self.assertEqual(leased.returncode, 0, leased.stderr)
                    self.assertEqual(ordinary.returncode, 0, ordinary.stderr)
                    result, expected = (
                        json.loads(leased.stdout),
                        json.loads(ordinary.stdout),
                    )
                    self.assertEqual(
                        result["resource_admission"],
                        {
                            "modeled_host_peak_bytes": peak,
                            "effective_host_limit_bytes": peak,
                            "owner": "native-direct-cpu-ks-host-lease-v1",
                        },
                    )
                    self.assertEqual(result["backend"], expected["backend"])
                    self.assertAlmostEqual(
                        result["energy_hartree"],
                        expected["energy_hartree"],
                        delta=1e-11,
                    )
                    if properties:
                        for actual_atom, expected_atom in zip(
                            result["forces_hartree_per_bohr"],
                            expected["forces_hartree_per_bohr"],
                            strict=True,
                        ):
                            for actual, reference in zip(
                                actual_atom, expected_atom, strict=True
                            ):
                                self.assertAlmostEqual(actual, reference, delta=1e-9)

    def test_cpu_3c_resource_plan_matches_prepared_lease(self) -> None:
        """Both the scalar host lease and the correction cap gate publication."""
        fixture = self.root / "h2-3c-lease.xyz"
        fixture.write_text("2\nBohr\nH 0 0 -.7\nH 0 0 .7\n")
        common = (
            str(fixture),
            "--units",
            "bohr",
            "--backend",
            "cpu",
            "--initial-guess",
            "none",
            "--json",
        )
        cases = [("rks", "cpu", ()), ("rks", "none", ())]
        if os.environ.get("GENERATIVEQC_TEST_CPU_FORCE_AOT") != "0":
            cases.extend(
                [
                    (
                        "uks",
                        "auto",
                        ("--charge", "1", "--multiplicity", "2", "--forces"),
                    ),
                    ("rks", "none", ("--forces",)),
                ]
            )
        for spin, fitting, properties in cases:
            with self.subTest(spin=spin, fitting=fitting, properties=properties):
                auxiliary = (
                    () if fitting == "none" else ("--auxiliary-basis", "def2-svp")
                )
                flags = (
                    *common,
                    "--method",
                    f"r2scan-3c-{spin}",
                    *auxiliary,
                    *properties,
                )
                fit = ("--density-fitting", fitting)
                quote = self.cli("resources", *flags, *fit)
                self.assertEqual(quote.returncode, 0, quote.stderr)
                plan = json.loads(quote.stdout)
                self.assertEqual(plan["status"], "feasible")
                self.assertEqual(
                    plan["host_fleet_composition"], "native-declared-capacity"
                )
                self.assertEqual(plan["item_inventory"]["ao_grid_cache"], 0)
                host = plan["peak_bytes"]["host"]
                correction = plan["correction_inventory"]["minimum_maximum_bytes"]
                self.assertGreater(plan["correction_inventory"]["gcp_host_bytes"], 0)
                for host_cap, correction_cap, diagnostic in (
                    (host - 1, correction, "allocation inventory exceeds host budget"),
                    (host, correction - 1, "named correction owners exceed"),
                ):
                    short = self.cli(
                        "run",
                        *flags,
                        *fit,
                        "--host-bytes",
                        str(host_cap),
                        "--dispersion-memory-bytes",
                        str(correction_cap),
                    )
                    self.assertNotEqual(short.returncode, 0)
                    self.assertEqual(short.stdout, "")
                    self.assertIn(diagnostic, short.stderr)

                leased = self.cli(
                    "run",
                    *flags,
                    *fit,
                    "--host-bytes",
                    str(host),
                    "--dispersion-memory-bytes",
                    str(correction),
                )
                explicit_mode = "cpu" if fitting == "auto" else fitting
                explicit = self.cli("run", *flags, "--density-fitting", explicit_mode)
                self.assertEqual(leased.returncode, 0, leased.stderr)
                self.assertEqual(explicit.returncode, 0, explicit.stderr)
                actual, reference = (
                    json.loads(leased.stdout),
                    json.loads(explicit.stdout),
                )
                self.assertEqual(
                    actual["method_ir_identity"], plan["method_ir_identity"]
                )
                self.assertEqual(actual["basis_identity"], plan["basis_identity"])
                admission = {
                    "modeled_host_peak_bytes": host,
                    "effective_host_limit_bytes": host,
                }
                if fitting == "none":
                    admission["owner"] = "native-direct-cpu-ks-host-lease-v1"
                self.assertEqual(actual.pop("resource_admission"), admission)
                self.assertEqual(actual.pop("density_fitting"), fitting)
                self.assertEqual(reference.pop("density_fitting"), explicit_mode)
                self.assertEqual(actual, reference)

    def test_preliminary_resource_and_run_share_exact_host_admission(self) -> None:
        """Retain all seeds, serialize source scratch, and honor the explicit cap."""
        molecule = str(SOURCE / "tests/data/h2_bohr.xyz")
        trace = self.root / "guess-admission.jsonl"
        self.env["GENERATIVEQC_DF_PROGRESS_TRACE"] = str(trace)
        cases = [
            ("rhf", "hf", ()),
            ("rhf", "lda", ()),
            ("rhf", "minao", ("--forces",)),
            ("rhf", "huckel", ("--forces",)),
            ("rhf", "auto", ("--forces",)),
        ]
        if os.environ.get("GENERATIVEQC_TEST_CPU_FORCE_AOT") != "0":
            cases += [
                ("pbe-rks", kind, ("--forces", "--grid-level", "0"))
                for kind in ("hf", "lda", "minao", "huckel", "auto")
            ]
        for method, kind, properties in cases:
            with self.subTest(method=method, kind=kind):
                args = (
                    molecule,
                    "--units",
                    "bohr",
                    "--method",
                    method,
                    *properties,
                    "--json",
                    "--energy-tolerance",
                    "1e-12",
                    "--density-tolerance",
                    "1e-10",
                )
                guess = ("--initial-guess", kind)

                def inventory(
                    *flags: str, code: int = 0, common: tuple[str, ...] = args
                ) -> dict:
                    """Dry runs must never enter the native SCF progress trace."""
                    command = self.cli("resources", *common, *flags)
                    self.assertEqual(command.returncode, code, command.stderr)
                    self.assertFalse(trace.exists())
                    return json.loads(command.stdout)

                core = inventory()["peak_bytes"]["host"]
                plan = inventory(*guess)
                guess_layout = plan["initial_guess_inventory"]
                self.assertEqual(guess_layout["kind"], kind)
                if kind == "auto":
                    self.assertEqual(guess_layout["resolved_kind"], "huckel")
                    explicit = inventory("--initial-guess", "huckel")
                    self.assertEqual(plan["peak_bytes"], explicit["peak_bytes"])
                    self.assertEqual(
                        guess_layout["required_numeric_bytes"],
                        explicit["initial_guess_inventory"]["required_numeric_bytes"],
                    )
                self.assertEqual(guess_layout["disposition"], "attempt")
                self.assertEqual(guess_layout["fleet_seed_bytes"], 32)
                required = guess_layout["required_numeric_bytes"]
                exact_guess = (*guess, "--initial-guess-bytes", str(required))
                peak = plan["peak_bytes"]["host"]
                self.assertEqual(
                    peak, core + 32 + guess_layout["serialized_workspace_bytes"]
                )
                exact_plan = inventory(*exact_guess)
                exact_layout = exact_plan["initial_guess_inventory"]
                self.assertEqual(exact_layout["maximum_numeric_bytes"], required)
                if kind in {"minao", "huckel", "auto"}:
                    # The identity hashes the resolved inventory, not the
                    # spelling of an equivalent default or explicit cap.
                    self.assertEqual(guess_layout["maximum_numeric_bytes"], required)
                    self.assertEqual(plan["identity"], exact_plan["identity"])
                else:
                    self.assertEqual(guess_layout["maximum_numeric_bytes"], 256 << 20)
                    self.assertNotEqual(plan["identity"], exact_plan["identity"])
                if os.environ.get("GENERATIVEQC_LARGE_CAPACITY_TESTS") == "1":
                    larger_guess = (*guess, "--initial-guess-bytes", str(required + 1))
                    self.assertNotEqual(
                        exact_plan["identity"], inventory(*larger_guess)["identity"]
                    )
                fleet_flags = ("--batch", "3")
                fleet = inventory(*exact_guess, *fleet_flags)
                self.assertEqual(
                    fleet["peak_bytes"]["host"]
                    - inventory(*fleet_flags)["peak_bytes"]["host"],
                    96 + guess_layout["serialized_workspace_bytes"],
                )
                short = ("--host-bytes", str(peak - 1))
                refused = inventory(*exact_guess, *short, code=2)
                self.assertEqual(refused["status"], "infeasible")
                run_refused = self.cli("run", *args, *exact_guess, *short)
                self.assertNotEqual(run_refused.returncode, 0, run_refused.stderr)
                self.assertFalse(run_refused.stdout or trace.exists())
                self.assertIn("exceeds host budget", run_refused.stderr)
                low_guess = (*guess, "--initial-guess-bytes", str(required - 1))
                skipped_plan = inventory(*low_guess, "--host-bytes", str(core))
                self.assertNotEqual(exact_plan["identity"], skipped_plan["identity"])
                self.assertEqual(skipped_plan["peak_bytes"]["host"], core)
                self.assertEqual(
                    skipped_plan["initial_guess_inventory"]["disposition"],
                    "budget_skipped",
                )
                for flags, cap, outcome in (
                    (exact_guess, peak, "used"),
                    (low_guess, core, "budget_skipped"),
                ):
                    run = self.cli("run", *args, *flags, "--host-bytes", str(cap))
                    self.assertEqual(run.returncode, 0, run.stderr)
                    result = json.loads(run.stdout)
                    actual = result["initial_guess"]
                    if kind == "auto":
                        self.assertEqual(actual["resolved_kind"], "huckel")
                    self.assertEqual(actual["preparation_numeric_capacity"], required)
                    self.assertEqual(actual["outcome"], outcome)
                    self.assertEqual(
                        result["resource_admission"]["modeled_host_peak_bytes"], cap
                    )
                    if outcome == "budget_skipped":
                        self.assertEqual(actual["preliminary_fock_builds"], 0)
                    if method == "rhf":
                        self.assertAlmostEqual(
                            result["energy_hartree"], -1.1167143251757508, delta=1e-8
                        )
                    trace.unlink(missing_ok=True)

    def test_explicit_native_initial_guesses_and_budget_boundary(self) -> None:
        """Exercise installed-style execution, native fallback, and oracle E/F."""
        arguments = (
            "run",
            str(SOURCE / "tests/data/h2_bohr.xyz"),
            "--units",
            "bohr",
            "--method",
            "rhf",
            "--energy-tolerance",
            "1e-12",
            "--density-tolerance",
            "1e-10",
            "--json",
        )
        # Independent PySCF/STO-3G H2 at 1.4 bohr; signs are physical forces.
        expected_energy = -1.1167143251757508
        for kind in ("none", "hf", "lda", "minao", "huckel"):
            with self.subTest(kind=kind):
                result = self.cli(*arguments, "--initial-guess", kind)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                payload = json.loads(result.stdout)
                self.assertAlmostEqual(
                    payload["energy_hartree"], expected_energy, delta=1e-8
                )
                if kind == "none":
                    self.assertNotIn("initial_guess", payload)
                else:
                    diagnostic = payload["initial_guess"]
                    self.assertEqual(diagnostic["kind"], kind)
                    self.assertEqual(diagnostic["outcome"], "used")
                    self.assertTrue(diagnostic["work_counters_complete"])
                    self.assertEqual(diagnostic["target_attempts"], 1)
                    self.assertGreater(diagnostic["preparation_numeric_capacity"], 0)
                if kind == "huckel":
                    capacity = payload["initial_guess"]["preparation_numeric_capacity"]
        for cap, outcome in (
            (0, "used"),
            (capacity, "used"),
            (capacity - 1, "budget_skipped"),
        ):
            with self.subTest(cap=cap):
                result = self.cli(
                    *arguments,
                    "--initial-guess",
                    "huckel",
                    "--initial-guess-bytes",
                    str(cap),
                    "--forces",
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                payload = json.loads(result.stdout)
                self.assertAlmostEqual(
                    payload["energy_hartree"], expected_energy, delta=1e-8
                )
                self.assertAlmostEqual(
                    payload["forces_hartree_per_bohr"][0][2],
                    0.028454057162506152,
                    delta=1e-6,
                )
                self.assertAlmostEqual(
                    payload["forces_hartree_per_bohr"][1][2],
                    -0.02845405716250593,
                    delta=1e-6,
                )
                diagnostic = payload["initial_guess"]
                self.assertEqual(diagnostic["outcome"], outcome)
                self.assertEqual(diagnostic["preparation_numeric_capacity"], capacity)
                if outcome == "budget_skipped":
                    self.assertEqual(diagnostic["preliminary_fock_builds"], 0)

    def test_preliminary_iteration_limit_preserves_target_fallback(self) -> None:
        """Exhausting atomic preparation reports its failure and still solves the target."""
        molecule = self.root / "water.xyz"
        molecule.write_text(
            "3\nwater in bohr\nO 0 0 0\n"
            "H 0 -1.43233673 1.10715266\nH 0 1.43233673 1.10715266\n"
        )
        args = ("run", str(molecule), "--units", "bohr", "--method", "rhf", "--json")
        core = self.cli(*args)
        bounded = self.cli(
            *args, "--initial-guess", "huckel", "--initial-guess-max-iterations", "1"
        )
        self.assertEqual(core.returncode, 0, core.stdout + core.stderr)
        self.assertEqual(bounded.returncode, 0, bounded.stdout + bounded.stderr)
        expected, actual = json.loads(core.stdout), json.loads(bounded.stdout)
        self.assertAlmostEqual(
            actual["energy_hartree"], expected["energy_hartree"], delta=1e-10
        )
        self.assertEqual(actual["initial_guess"]["outcome"], "preparation_failed")
        self.assertGreater(actual["initial_guess"]["preliminary_fock_builds"], 0)

    def test_initial_guess_invalid_and_unsupported_choices(self) -> None:
        """A requested policy must fail explicitly rather than be ignored."""
        input_path = str(SOURCE / "tests/data/h2_bohr.xyz")
        for command, flags in (
            ("run", ("--initial-guess", "unknown")),
            ("run", ("--initial-guess-bytes", "1")),
            ("run", ("--initial-guess", "none", "--initial-guess-bytes", "1")),
            ("run", ("--initial-guess", "huckel", "--initial-guess-bytes", "-1")),
            (
                "run",
                ("--initial-guess", "huckel", "--initial-guess-max-iterations", "0"),
            ),
            ("resources", ("--initial-guess", "huckel", "--backend", "cuda")),
            ("run", ("--initial-guess", "auto", "--backend", "cuda")),
            ("run", ("--initial-guess", "auto", "--precision", "auto")),
            ("run", ("--initial-guess", "minao", "--density-fitting", "cpu")),
            ("resources", ("--initial-guess", "auto", "--method", "uhf")),
            ("optimize", ("--initial-guess", "auto")),
            (
                "resources",
                ("--initial-guess", "huckel", "--initial-guess-max-iterations", "65"),
            ),
            ("resources", ("--initial-guess", "lda", "--forces")),
            ("optimize", ("--initial-guess", "huckel")),
            ("hessian", ("--initial-guess", "huckel")),
            ("run", ("--method", "gfn2-xtb", "--initial-guess", "huckel")),
            ("run", ("--method", "mp2", "--initial-guess", "huckel")),
            (
                "run",
                ("--method", "uhf", "--multiplicity", "3", "--initial-guess", "huckel"),
            ),
        ):
            with self.subTest(command=command, flags=flags):
                result = self.cli(
                    command, input_path, "--units", "bohr", "--method", "rhf", *flags
                )
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertNotIn("energy_hartree", result.stdout)

    def test_owned_device_cap_is_run_only_and_never_falls_back_to_cpu(self) -> None:
        arguments = (
            str(SOURCE / "tests/data/h2_bohr.xyz"),
            "--units",
            "bohr",
            "--method",
            "rhf",
            "--basis",
            "sto-3g",
            "--backend",
            "cpu",
            "--json",
        )
        ordinary = self.cli("run", *arguments)
        self.assertEqual(ordinary.returncode, 0, ordinary.stderr)
        payload = json.loads(ordinary.stdout)
        self.assertNotIn("owned_device_resources", payload)
        self.assertAlmostEqual(payload["energy_hartree"], -1.1167143251757694, places=9)
        for limit in ("0", "4096"):
            refused = self.cli("run", *arguments, "--owned-device-bytes", limit)
            self.assertNotEqual(refused.returncode, 0)
            self.assertNotIn('"energy_hartree"', refused.stdout)
            self.assertTrue(refused.stderr)
        for invalid in ("-1", "18446744073709551616", "not-bytes"):
            refused = self.cli("run", *arguments, "--owned-device-bytes", invalid)
            self.assertEqual(refused.returncode, 2, refused.stderr)
        for command in ("resources", "hessian", "optimize"):
            refused = self.cli(command, *arguments, "--owned-device-bytes", "4096")
            self.assertEqual(refused.returncode, 2, refused.stderr)

    def test_named_ks_owned_device_cap_rejected_before_input(self) -> None:
        """Reject an unimplemented ownership cap before file or device work."""
        missing = str(self.root / "missing.xyz")
        for method in ("pbe0-rks", "r2scan-3c-rks"):
            for backend in ("cpu", "cuda"):
                for limit in ("0", "4096"):
                    method_flags = ("--method", method)
                    cap_flags = ("--owned-device-bytes", limit)
                    for flags in (
                        (*method_flags, *cap_flags),
                        (*cap_flags, *method_flags),
                    ):
                        with self.subTest(
                            method=method, backend=backend, limit=limit, flags=flags
                        ):
                            result = self.cli(
                                "run", missing, "--backend", backend, *flags
                            )
                            self.assertEqual(result.returncode, 2, result.stderr)
                            diagnostic = result.stderr.partition("\n")[0]
                            self.assertIn("--owned-device-bytes", diagnostic)
                            self.assertIn("named KS", diagnostic)
                            self.assertNotIn("cannot open XYZ", diagnostic)
                            self.assertEqual(result.stdout, "")

    def test_owned_device_cap_uses_final_method_selection(self) -> None:
        """A superseded selector must neither reject RHF nor admit named KS."""
        missing = str(self.root / "missing.xyz")
        for backend in ("cpu", "cuda"):
            for limit in ("0", "4096"):
                for first, last in (("pbe0-rks", "rhf"), ("rhf", "pbe0-rks")):
                    with self.subTest(backend=backend, limit=limit, final=last):
                        result = self.cli(
                            "run",
                            missing,
                            "--backend",
                            backend,
                            "--method",
                            first,
                            "--owned-device-bytes",
                            limit,
                            "--method",
                            last,
                        )
                        self.assertEqual(result.returncode, 2, result.stderr)
                        self.assertEqual(result.stdout, "")
                        diagnostic = result.stderr.partition("\n")[0]
                        if last == "rhf":
                            self.assertIn("cannot open XYZ", diagnostic)
                            self.assertNotIn("named KS", diagnostic)
                        else:
                            self.assertIn("--owned-device-bytes", diagnostic)
                            self.assertIn("named KS", diagnostic)
                            self.assertNotIn("cannot open XYZ", diagnostic)

    def test_named_ks_without_owned_cap_still_reads_input(self) -> None:
        """Omitting the cap leaves ordinary named-program input handling intact."""
        missing = str(self.root / "missing.xyz")
        for method in ("pbe0-rks", "r2scan-3c-rks"):
            for backend in ("cpu", "cuda"):
                with self.subTest(method=method, backend=backend):
                    result = self.cli(
                        "run",
                        missing,
                        "--method",
                        method,
                        "--backend",
                        backend,
                    )
                    self.assertEqual(result.returncode, 2, result.stderr)
                    # Usage lists every option; inspect the actual error, not its help.
                    diagnostic = result.stderr.partition("\n")[0]
                    self.assertEqual(
                        diagnostic, f"generativeqc: cannot open XYZ input: {missing}"
                    )
                    self.assertNotIn("--owned-device-bytes", diagnostic)
                    self.assertEqual(result.stdout, "")

    def bundle(self) -> Path:
        directory = self.root / "bundle"
        directory.mkdir()
        schedule = {
            "kind": "shell_task",
            "block_threads": 128,
            "unicode": "雪🐈",
            "float": 1.0e-7,
        }
        device = {
            "name": "synthetic-only",
            "major": 12,
            "minor": 0,
            "runtime_version": 12090,
            "driver_version": 13000,
            "release_build": 1,
            "fast_compile": 0,
        }
        kernel = {
            "shell_class": "ssss",
            "consumer": "fock",
            "schedule": schedule,
            "schedule_hash": digest(schedule),
            "source_hash": "b" * 64,
            "gates": dict.fromkeys(
                ("target", "resources", "numerical", "performance", "endpoint"), "pass"
            ),
        }
        evidence = {
            "endpoint": {"passed": True},
            "candidates": [
                {
                    "shell_class": "ssss",
                    "consumer": "fock",
                    "accepted": True,
                    "selected_trial": "fixture",
                    "tuning": {
                        "winners": [
                            {
                                "trial_key": "fixture",
                                "schedule": schedule,
                                "production_validation": {"accepted": True},
                            }
                        ]
                    },
                    "isolated": {
                        "passed": True,
                        "source_hash": "b" * 64,
                        "schedule_hash": digest(schedule),
                        "device": {
                            "name": device["name"],
                            "major": 12,
                            "minor": 0,
                            "runtime": 12090,
                            "driver": 13000,
                        },
                        "errors": {"fixture": {"passed": True}},
                    },
                    "endpoint": {"passed": True},
                }
            ],
        }
        (directory / "libgenerativeqc.so").write_bytes(
            b"synthetic artifact; not executable"
        )
        (directory / "manifest.json").write_text("{}")
        (directory / "evidence.json").write_text(json.dumps(evidence))
        profile = {
            "schema": "generativeqc.local_profile",
            "schema_version": 1,
            "identity": {
                "schema": 1,
                "source_identity": "a" * 64,
                "policy": {
                    "precision": "fp64",
                    "spin": ["rhf", "uhf"],
                    "consumers": ["fock", "force"],
                },
                "device": device,
            },
            "toolchain": {"nvcc": "synthetic", "ptxas": "synthetic"},
            "kernels": [kernel],
            "artifacts": {},
        }
        self.write_profile(directory, profile)
        return directory

    @staticmethod
    def write_profile(directory: Path, profile: dict) -> None:
        profile["artifacts"] = {
            name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in ("libgenerativeqc.so", "manifest.json", "evidence.json")
        }
        (directory / "profile.json").write_text(json.dumps(profile))

    def test_run_and_optimize_scf_controls_reach_native_preparation(self) -> None:
        """Capture public descriptors, then exit before any scientific execution."""
        if (
            sys.platform != "linux"
            or os.environ.get("GENERATIVEQC_TEST_MONOLITHIC") == "1"
        ):
            self.skipTest("SCF capture requires the Linux shared-core CLI")
        self.env["LD_PRELOAD"] = str(PROFILE_PROBE)
        self.env["GQC_TEST_CAPTURE_SCF"] = "1"
        for command in ("run", "optimize"):
            for method in (
                "rhf",
                "uhf",
                "pbe-rks",
                "pbe-uks",
                "mp2",
                "ump2",
                "rccsd",
                "gfn2-xtb",
            ):
                correlated = method in ("mp2", "ump2", "rccsd")
                if correlated:
                    energy, density = 1e-12, 1e-10
                elif method == "gfn2-xtb":
                    energy, density = 1e-10, 1e-8
                else:
                    energy, density = 1e-9, 1e-5
                screening = 0.0 if correlated or method == "gfn2-xtb" else 1e-14
                cases = (
                    ((), energy, density, screening, 100),
                    (("--energy-tolerance", "3e-11"), 3e-11, density, screening, 100),
                    (("--density-tolerance", "7e-9"), energy, 7e-9, screening, 100),
                    (
                        (
                            "--energy-tolerance",
                            "3e-11",
                            "--density-tolerance",
                            "7e-9",
                            "--max-iterations",
                            "17",
                        ),
                        3e-11,
                        7e-9,
                        screening,
                        17,
                    ),
                )
                for (
                    arguments,
                    expected_energy,
                    expected_density,
                    expected_screening,
                    iterations,
                ) in cases:
                    with self.subTest(
                        command=command, method=method, arguments=arguments
                    ):
                        run = self.cli(
                            command,
                            str(SOURCE / "tests/data/h2_bohr.xyz"),
                            "--units",
                            "bohr",
                            "--method",
                            method,
                            "--backend",
                            "cpu",
                            *(("--stages", method) if command == "optimize" else ()),
                            *arguments,
                        )
                        self.assertEqual(run.returncode, 86, run.stdout + run.stderr)
                        self.assertEqual(
                            json.loads(run.stderr),
                            {
                                "energy_tolerance": expected_energy,
                                "density_tolerance": expected_density,
                                "screening_tolerance": expected_screening,
                                "max_iterations": iterations,
                            },
                        )

    def test_resources_scf_controls_and_cuda_admission(self) -> None:
        """Check dry-run controls and inputs to both CUDA HF admission paths."""
        if (
            sys.platform != "linux"
            or os.environ.get("GENERATIVEQC_TEST_MONOLITHIC") == "1"
        ):
            self.skipTest("SCF capture requires the Linux shared-core CLI")
        self.env["LD_PRELOAD"] = str(PROFILE_PROBE)
        self.env["GQC_TEST_CAPTURE_SCF"] = "1"
        cases = (
            ((), 1e-9, 1e-5),
            (("--energy-tolerance", "3e-11"), 3e-11, 1e-5),
            (("--density-tolerance", "7e-9"), 1e-9, 7e-9),
            (
                ("--energy-tolerance", "3e-11", "--density-tolerance", "7e-9"),
                3e-11,
                7e-9,
            ),
        )
        for method in ("rhf", "uhf", *KS_INVENTORY_METHODS):
            backends = (
                ("cpu", "cuda", "cuda-df") if method in ("rhf", "uhf") else ("cpu",)
            )
            for backend in backends:
                for arguments, energy, density in cases:
                    with self.subTest(
                        method=method, backend=backend, arguments=arguments
                    ):
                        run = self.resources(
                            "--method",
                            method,
                            "--backend",
                            "cpu" if backend == "cpu" else "cuda",
                            *(
                                ("--density-fitting", "cuda")
                                if backend == "cuda-df"
                                else ()
                            ),
                            *arguments,
                        )
                        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                        controls = json.loads(run.stdout)["controls"]
                        self.assertEqual(controls["energy_tolerance"], energy)
                        self.assertEqual(controls["density_tolerance"], density)
                        self.assertEqual(controls["screening_tolerance"], 1e-14)
                        self.assertEqual(controls["max_iterations"], 100)
                        if backend == "cuda":
                            self.assertEqual(
                                json.loads(run.stderr),
                                {
                                    "energy_tolerance": energy,
                                    "screening_tolerance": 1e-14,
                                },
                            )
                        elif backend == "cuda-df":
                            self.assertEqual(run.stderr, "")

    def test_canonical_json_matches_python(self) -> None:
        generator = random.Random(20261011)
        numbers = [
            0.0,
            -0.0,
            1e-4,
            1e-5,
            1e15,
            1e16,
            1e-7,
            5e-324,
            sys.float_info.max,
            9007199254740991.0,
        ]
        for _ in range(1000):
            value = math.ldexp(generator.random(), generator.randrange(-1074, 1024))
            if math.isfinite(value):
                numbers.append(value)
        values = [
            {"snow": "雪🐈", "value": value, "nested": [True, None, 7]}
            for value in numbers
        ]
        run = subprocess.run(
            [str(PROBE)],
            input="\n".join(map(json.dumps, values)) + "\n",
            text=True,
            capture_output=True,
            check=True,
            timeout=30,
        )
        rows = run.stdout.splitlines()
        self.assertEqual(len(rows), 2 * len(values))
        for index, value in enumerate(values):
            self.assertEqual(rows[2 * index], canonical(value))
            self.assertEqual(rows[2 * index + 1], digest(value))

    def test_hf_phase_inventory_and_fleet_scaling(self) -> None:
        one = self.resources()
        self.assertEqual(one.returncode, 0, one.stderr)
        plan = json.loads(one.stdout)
        self.assertEqual(
            plan["item_inventory"],
            {
                "preparation": 60360,
                "iteration": 5312,
                "finalization": 5312,
                "integral_state": 1392,
            },
        )
        self.assertEqual(plan["peak_bytes"]["host"], 62152)
        many = json.loads(self.resources("--batch", "4").stdout)
        self.assertEqual(many["peak_bytes"]["host"], 60360 + 4 * 1792)
        self.assertEqual(many["resident_bytes"]["pageable"], 4 * 1792)
        payload = copy.deepcopy(plan)
        identity = payload.pop("identity")
        self.assertEqual(identity, digest(payload))

    def test_cpu_hf_cli_uses_shared_native_host_inventory(self) -> None:
        """The installed CLI and Python bridge use the same phase capacities."""
        library = ctypes.CDLL(str(cli_library_path()))
        query = library.generativeqc_resource_hf_cpu_host_v1
        query.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
        ]
        query.restype = ctypes.c_int
        for method in ("rhf", "uhf"):
            for fitted in (False, True):
                with self.subTest(method=method, fitted=fitted):
                    arguments = ["--method", method]
                    if fitted:
                        arguments += ["--density-fitting", "cpu"]
                    run = self.resources(*arguments)
                    self.assertEqual(run.returncode, 0, run.stderr)
                    plan = json.loads(run.stdout)
                    auxiliary = plan.get("auxiliary") or {}
                    shape = (ctypes.c_uint64 * 10)(
                        2,
                        2,
                        2,
                        1 if method == "rhf" else 2,
                        0,
                        8,
                        auxiliary.get("nbf", 0),
                        auxiliary.get("cartesian_nbf", 0),
                        auxiliary.get("maximum_angular", 0),
                        0,
                    )
                    values = (ctypes.c_uint64 * 4)()
                    self.assertEqual(query(shape, len(shape), values, len(values)), 0)
                    self.assertEqual(
                        plan["item_inventory"],
                        dict(
                            zip(
                                (
                                    "preparation",
                                    "iteration",
                                    "finalization",
                                    "integral_state",
                                ),
                                values,
                                strict=True,
                            )
                        ),
                    )

    def test_direct_cpu_uhf_run_enforces_quoted_host_peak(self) -> None:
        molecule = self.root / "heh.xyz"
        molecule.write_text("2\nBohr\nHe .03 -.02 .01\nH .15 .13 1.5\n")
        trace = self.root / "uhf-host.jsonl"
        self.env["GENERATIVEQC_DF_PROGRESS_TRACE"] = str(trace)
        common = (
            str(molecule),
            "--units",
            "bohr",
            "--method",
            "uhf",
            "--multiplicity",
            "2",
        )
        for representation, product in (
            ("cartesian", ()),
            ("spherical", ("--forces",)),
        ):
            with self.subTest(representation=representation, product=product):
                flags = (*common, "--representation", representation, *product)
                plan = self.cli("resources", *flags)
                self.assertEqual(plan.returncode, 0, plan.stderr)
                peak = json.loads(plan.stdout)["peak_bytes"]["host"]
                short = self.cli("run", *flags, "--host-bytes", str(peak - 1), "--json")
                self.assertNotEqual(short.returncode, 0)
                self.assertEqual(short.stdout, "")
                self.assertIn("allocation inventory exceeds host budget", short.stderr)
                self.assertFalse(trace.exists())

                exact = self.cli("run", *flags, "--host-bytes", str(peak), "--json")
                self.assertEqual(exact.returncode, 0, exact.stderr)
                self.assertTrue(trace.exists())
                unbounded = self.cli("run", *flags, "--json")
                self.assertEqual(unbounded.returncode, 0, unbounded.stderr)
                result = json.loads(exact.stdout)
                self.assertEqual(
                    result.pop("resource_admission"),
                    {
                        "modeled_host_peak_bytes": peak,
                        "effective_host_limit_bytes": peak,
                        "owner": "native-cpu-hf-host-lease-v1",
                    },
                )
                self.assertEqual(result, json.loads(unbounded.stdout))
                trace.unlink()

        fitted_plan = json.loads(
            self.cli("resources", *common, "--density-fitting", "cpu").stdout
        )
        fitted_peak = fitted_plan["peak_bytes"]["host"]
        fitted_short = self.cli(
            "run",
            *common,
            "--density-fitting",
            "cpu",
            "--host-bytes",
            str(fitted_peak - 1),
            "--json",
        )
        self.assertNotEqual(fitted_short.returncode, 0)
        self.assertEqual(fitted_short.stdout, "")
        self.assertFalse(trace.exists())

        fitted_exact = self.cli(
            "run",
            *common,
            "--density-fitting",
            "cpu",
            "--host-bytes",
            str(fitted_peak),
            "--json",
        )
        self.assertEqual(fitted_exact.returncode, 0, fitted_exact.stderr)
        fitted_payload = json.loads(fitted_exact.stdout)
        self.assertEqual(
            fitted_payload["resource_admission"],
            {
                "modeled_host_peak_bytes": fitted_peak,
                "effective_host_limit_bytes": fitted_peak,
                "owner": "native-cpu-hf-host-lease-v1",
            },
        )
        trace.unlink(missing_ok=True)

        unsupported_fit = self.cli(
            "run",
            *common,
            "--density-fitting",
            "auto",
            "--host-bytes",
            "1048576",
            "--json",
        )
        self.assertNotEqual(unsupported_fit.returncode, 0)
        self.assertEqual(unsupported_fit.stdout, "")
        self.assertIn(
            "requires a supported FP64 CPU HF or KS inventory", unsupported_fit.stderr
        )
        self.assertFalse(trace.exists())

    def test_cpu_hf_cli_fleet_uses_shared_native_aggregation(self) -> None:
        """Homogeneous CLI batches and native ragged descriptors have equal bounds."""
        library = ctypes.CDLL(str(cli_library_path()))
        query = library.generativeqc_resource_hf_cpu_fleet_v1
        query.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
        ]
        query.restype = ctypes.c_int
        for method in ("rhf", "uhf"):
            for fitted in (False, True):
                with self.subTest(method=method, fitted=fitted):
                    arguments = ["--method", method, "--batch", "3"]
                    if fitted:
                        arguments += ["--density-fitting", "cpu"]
                    run = self.resources(*arguments)
                    self.assertEqual(run.returncode, 0, run.stderr)
                    plan = json.loads(run.stdout)
                    orbital, auxiliary = plan["orbital"], plan.get("auxiliary") or {}
                    item = (
                        2,
                        orbital["nbf"],
                        orbital["cartesian_nbf"],
                        1 if method == "rhf" else 2,
                        orbital["maximum_angular"],
                        8,
                        auxiliary.get("nbf", 0),
                        auxiliary.get("cartesian_nbf", 0),
                        auxiliary.get("maximum_angular", 0),
                        0,
                        orbital["shells"],
                        orbital["primitives"],
                        auxiliary.get("shells", 0),
                        auxiliary.get("primitives", 0),
                    )
                    shapes = (ctypes.c_uint64 * 42)(*(item * 3))
                    values = (ctypes.c_uint64 * 15)()
                    self.assertEqual(query(shapes, len(shapes), values, len(values)), 0)
                    self.assertEqual(values[0], plan["resident_bytes"]["pageable"])
                    self.assertEqual(values[2], plan["peak_bytes"]["host"])
                    self.assertEqual(values[1], values[2] - values[0])
                    self.assertEqual(list(values[3:7]), list(values[7:11]))
                    self.assertEqual(list(values[7:11]), list(values[11:15]))

    def test_budget_reserve_headroom_and_zero(self) -> None:
        for arguments in (
            ("--host-bytes", "0"),
            ("--host-bytes", "62151"),
            ("--host-bytes", "62152", "--host-reserve-bytes", "1"),
            ("--host-bytes", "62152", "--headroom-fraction", "0.01"),
        ):
            result = self.resources(*arguments)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertEqual(json.loads(result.stdout)["status"], "infeasible")
        self.assertEqual(self.resources("--host-bytes", "62152").returncode, 0)
        self.assertEqual(
            self.resources(
                "--pinned-host-bytes", "0", "--device-bytes", "0"
            ).returncode,
            0,
        )

    def test_shared_composition_owner_preserves_exact_method_limits(self) -> None:
        for method in ("rhf", "uhf", *KS_INVENTORY_METHODS):
            with self.subTest(method=method):
                options = ("--method", method)
                initial = self.resources(*options)
                self.assertEqual(initial.returncode, 0, initial.stderr)
                plan = json.loads(initial.stdout)
                self.assertEqual(
                    plan["composition_inventory"], "native-resource-composition-v1"
                )
                peak = plan["peak_bytes"]["host"]
                for difference in (-1, 0):
                    checked = self.resources(
                        *options, "--host-bytes", str(peak + difference)
                    )
                    self.assertEqual(
                        checked.returncode, 0 if difference == 0 else 2, checked.stderr
                    )
                    self.assertEqual(
                        json.loads(checked.stdout)["peak_bytes"], plan["peak_bytes"]
                    )

    def test_large_budget_headroom_matches_exact_ieee_rational(self) -> None:
        for capacity, fraction in (
            (2**63 - 1, 0.5),
            (2**53 + 1, 0.1),
            (2**63 - 1, 1e-16),
            (2**63 - 1, 5e-324),
        ):
            run = self.resources(
                "--host-bytes", str(capacity), "--headroom-fraction", str(fraction)
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            numerator, denominator = fraction.as_integer_ratio()
            expected = (
                capacity - (capacity * numerator + denominator - 1) // denominator
            )
            self.assertEqual(json.loads(run.stdout)["limits"]["host"], expected)

    def test_cuda_hf_fleet_matches_compiled_abi_and_exact_budgets(self) -> None:
        """Interpose only synthetic GPU leaves; execute the real CLI/ABI owner."""
        if sys.platform != "linux":
            self.skipTest("host-only interposition fixture requires Linux")
        library = ctypes.CDLL(str(cli_library_path()))
        query = library.generativeqc_resource_hf_cuda_fleet_v1
        query.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
        ]
        query.restype = ctypes.c_int
        self.env["LD_PRELOAD"] = str(PROFILE_PROBE)
        for method in ("rhf", "uhf"):
            for history in (0, 8, 64):
                for batch in (1, 3):
                    with self.subTest(method=method, history=history, batch=batch):
                        arguments = (
                            "--backend",
                            "cuda",
                            "--method",
                            method,
                            "--diis-history",
                            str(history),
                            "--batch",
                            str(batch),
                        )
                        run = self.resources(*arguments)
                        self.assertEqual(run.returncode, 0, run.stderr)
                        plan = json.loads(run.stdout)
                        orbital = plan["orbital"]
                        spins = 1 if method == "rhf" else 2
                        effective_history = plan["controls"]["diis_history"]
                        arena = (
                            4096
                            + 128 * orbital["nbf"]
                            + 16 * effective_history
                            + 32 * spins
                        )
                        staging = 256 + 64 * orbital["nbf"]
                        shape = (
                            2,
                            orbital["nbf"],
                            orbital["cartesian_nbf"],
                            orbital["shells"],
                            orbital["primitives"],
                            spins,
                            arena,
                            staging,
                            0,
                        )
                        shapes = (ctypes.c_uint64 * (9 * batch))(*(shape * batch))
                        values = (ctypes.c_uint64 * (4 + 3 * batch))()
                        self.assertEqual(
                            query(shapes, len(shapes), values, len(values)), 0
                        )
                        self.assertEqual(
                            plan["cuda_hf_fleet_composition"],
                            "native-declared-capacity",
                        )
                        self.assertEqual(plan["resident_bytes"]["device:0"], values[0])
                        self.assertEqual(plan["peak_bytes"]["device:0"], values[2])
                        self.assertEqual(plan["peak_bytes"]["host"], values[3])
                        self.assertEqual(
                            plan["item_inventory"],
                            {
                                "arena": values[4],
                                "host": values[5],
                                "ecp_workspace": values[6],
                            },
                        )
                        for space in ("host", "device"):
                            peak = plan["peak_bytes"][
                                "host" if space == "host" else "device:0"
                            ]
                            for difference in (0, -1):
                                checked = self.resources(
                                    *arguments,
                                    f"--{space}-bytes",
                                    str(peak + difference),
                                )
                                self.assertEqual(
                                    checked.returncode,
                                    0 if difference == 0 else 2,
                                    checked.stderr,
                                )
                                self.assertEqual(
                                    json.loads(checked.stdout)["peak_bytes"],
                                    plan["peak_bytes"],
                                )

    def test_cuda_df_native_capacities_match_python_inventory_without_gpu(self) -> None:
        if sys.platform != "linux":
            self.skipTest("host-only interposition fixture requires Linux")
        sys.path.insert(0, str(SOURCE / "python"))
        try:
            from generativeqc.resources_hf_df import cuda_df_candidates
        except ImportError:
            self.skipTest(
                "optional Python resource reference dependencies are unavailable"
            )
        from unittest.mock import patch

        library = ctypes.CDLL(str(cli_library_path()))
        orbital = {"nbf": 2, "cartesian_nbf": 2, "shells": 2, "primitives": 6}
        item = {
            "atoms": 2,
            "orbital": orbital,
            "auxiliary": orbital,
            "electrons": {"nalpha": 1, "nbeta": 1},
            "spins": 1,
        }
        self.env["LD_PRELOAD"] = str(PROFILE_PROBE)
        for storage in ("auto", "packed", "packed-single"):
            self.env["GENERATIVEQC_DF_VALUE_STORAGE"] = storage
            with patch.dict(os.environ, {"GENERATIVEQC_DF_VALUE_STORAGE": storage}):
                reference = cuda_df_candidates(
                    library,
                    [item] * 4,
                    diis_history=8,
                    device=0,
                    first_phase=0,
                    last_phase=0,
                )
            result = self.resources(
                "--backend", "cuda", "--density-fitting", "cuda", "--batch", "4"
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            plan = json.loads(result.stdout)
            self.assertEqual(len(plan["candidates"]), len(reference))
            for actual, expected in zip(plan["candidates"], reference, strict=True):
                self.assertEqual(actual["name"], expected.name)
                self.assertEqual(actual["retained_device"], expected.estimates[0].bytes)
                self.assertEqual(
                    actual["workspace_device"], expected.estimates[1].bytes
                )
                self.assertEqual(actual["retained_host"], expected.estimates[2].bytes)
                self.assertEqual(actual["workspace_host"], expected.estimates[3].bytes)
                self.assertEqual(
                    actual["runtime_allowance_device"], expected.estimates[4].bytes
                )
            rejected = self.resources(
                "--backend",
                "cuda",
                "--density-fitting",
                "cuda",
                "--batch",
                "4",
                "--host-bytes",
                "0",
                "--device-bytes",
                "0",
            )
            self.assertEqual(rejected.returncode, 2, rejected.stderr)
            diagnostic = json.loads(rejected.stdout)
            least_excess = min(
                enumerate(reference),
                key=lambda entry: (
                    sum(estimate.bytes for estimate in entry[1].estimates),
                    entry[0],
                    entry[1].name,
                ),
            )[1]
            self.assertEqual(diagnostic["status"], "infeasible")
            self.assertEqual(diagnostic["selection"], least_excess.name)

    def test_budgeted_cuda_df_above_legacy_ao_limits_without_gpu(self) -> None:
        """The CLI composes the real DF inventory without loading any CUDA provider."""
        geometry = self.root / "water33.xyz"
        # Distinct nonoverlapping centers; planning needs only the basis topology.
        sites = [
            f"{element} {molecule * 8 + offset} {height} 0"
            for molecule in range(33)
            for element, offset, height in (("O", 0, 0), ("H", -1, 1), ("H", 1, 1))
        ]
        geometry.write_text(
            f"{len(sites)}\nsynthetic waters\n" + "\n".join(sites) + "\n"
        )
        self.env["GENERATIVEQC_DF_VALUE_STORAGE"] = "auto"
        self.env["GENERATIVEQC_DF_EXCHANGE"] = "auto"
        arguments = (
            "resources",
            str(geometry),
            "--units",
            "bohr",
            "--backend",
            "cuda",
            "--basis",
            "def2-svp",
            "--auxiliary-basis",
            "def2-svp",
            "--density-fitting",
            "cuda",
        )
        unbudgeted = self.cli(*arguments)
        self.assertEqual(unbudgeted.returncode, 2, unbudgeted.stderr)
        self.assertIn(
            "explicitly budgeted RHF", json.loads(unbudgeted.stdout)["diagnostic"]
        )

        budgeted = (*arguments, "--density-fitting-memory-bytes", str(2 << 30))
        result = self.cli(*budgeted)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        plan = json.loads(result.stdout)
        self.assertGreater(plan["orbital"]["nbf"], 768)
        self.assertGreater(plan["auxiliary"]["nbf"], 768)
        self.assertEqual(plan["selection"], "cuda-df-source")
        peak = plan["peak_bytes"]["device"]
        for limit, code in ((peak, 0), (peak - 1, 2)):
            checked = self.cli(*budgeted, "--device-bytes", str(limit))
            self.assertEqual(checked.returncode, code, checked.stdout + checked.stderr)
            self.assertEqual(
                json.loads(checked.stdout)["peak_bytes"], plan["peak_bytes"]
            )

    def test_cuda_df_shared_source_owner_and_byte_caps_without_gpu(self) -> None:
        """Actual CLI/DF composition with no device initialization."""
        sys.path.insert(0, str(SOURCE / "python"))
        try:
            from generativeqc.resources_hf_df import cuda_df_candidates
        except ImportError:
            self.skipTest("optional Python inventory dependencies are unavailable")
        from unittest.mock import patch

        library = ctypes.CDLL(str(cli_library_path()))
        orbital = {"nbf": 2, "cartesian_nbf": 2, "shells": 2, "primitives": 6}
        for storage in ("auto", "dense", "packed", "packed-single"):
            for exchange in ("auto", "occupied"):
                controls = {
                    "GENERATIVEQC_DF_VALUE_STORAGE": storage,
                    "GENERATIVEQC_DF_EXCHANGE": exchange,
                }
                self.env.update(controls)
                for method, spins in (("rhf", 1), ("uhf", 2)):
                    item = {
                        "atoms": 2,
                        "orbital": orbital,
                        "auxiliary": orbital,
                        "electrons": {"nalpha": 1, "nbeta": 1},
                        "spins": spins,
                    }
                    for batch in (1, 3):
                        with self.subTest(
                            storage=storage,
                            exchange=exchange,
                            method=method,
                            batch=batch,
                        ):
                            with patch.dict(os.environ, controls):
                                reference = cuda_df_candidates(
                                    library,
                                    [item] * batch,
                                    diis_history=8,
                                    device=0,
                                    first_phase=0,
                                    last_phase=0,
                                    requested_budget=64 << 20,
                                )
                            arguments = (
                                "--backend",
                                "cuda",
                                "--density-fitting",
                                "cuda",
                                "--method",
                                method,
                                "--batch",
                                str(batch),
                                "--density-fitting-memory-bytes",
                                str(64 << 20),
                            )
                            result = self.resources(*arguments)
                            self.assertEqual(result.returncode, 0, result.stderr)
                            plan = json.loads(result.stdout)
                            self.assertEqual(len(reference), 1)
                            self.assertEqual(len(plan["candidates"]), 1)
                            actual, expected = plan["candidates"][0], reference[0]
                            self.assertEqual(actual["name"], expected.name)
                            for key, estimate in zip(
                                (
                                    "retained_device",
                                    "workspace_device",
                                    "retained_host",
                                    "workspace_host",
                                    "runtime_allowance_device",
                                ),
                                expected.estimates,
                                strict=True,
                            ):
                                self.assertEqual(actual[key], estimate.bytes)
                            for space in ("host", "device"):
                                peak = plan["peak_bytes"][space]
                                for difference in (-1, 0):
                                    checked = self.resources(
                                        *arguments,
                                        f"--{space}-bytes",
                                        str(peak + difference),
                                    )
                                    self.assertEqual(
                                        checked.returncode,
                                        0 if difference == 0 else 2,
                                        checked.stderr,
                                    )
                                    self.assertEqual(
                                        json.loads(checked.stdout)["peak_bytes"],
                                        plan["peak_bytes"],
                                    )

    def test_df_and_ks_have_real_inventories(self) -> None:
        fitted = self.resources(
            "--density-fitting", "cpu", "--auxiliary-basis", "def2-svp"
        )
        self.assertEqual(fitted.returncode, 0, fitted.stderr)
        self.assertGreater(json.loads(fitted.stdout)["peak_bytes"]["host"], 62152)
        for method in ("lda-rks", "pbe-rks", "lda-uks", "pbe-uks"):
            run = self.resources("--method", method)
            self.assertEqual(run.returncode, 0, run.stderr)
            plan = json.loads(run.stdout)
            self.assertGreater(plan["item_inventory"]["retained"], 1000)
        unsupported = self.resources(
            "--method", "pbe-rks", "--forces", "--backend", "cuda"
        )
        self.assertEqual(unsupported.returncode, 2)
        self.assertEqual(json.loads(unsupported.stdout)["status"], "unsupported")

    def test_cpu_ks_cli_uses_shared_native_fleet_inventory(self) -> None:
        """Homogeneous repeats retain each owner but share the phase workspace."""
        library = ctypes.CDLL(str(cli_library_path()))
        query = library.generativeqc_resource_ks_cpu_fleet_v1
        query.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
        ]
        query.restype = ctypes.c_int
        for method in CPU_KS_INVENTORY_METHODS:
            with self.subTest(method=method):
                run = self.resources(
                    "--method", method, "--batch", "3", "--max-iterations", "250"
                )
                self.assertEqual(run.returncode, 0, run.stderr)
                plan = json.loads(run.stdout)
                radial, polar, _ = plan["controls"]["grid"]
                item = (
                    2,
                    2,
                    2,
                    2,
                    6,
                    2 if method.endswith("uks") else 1,
                    0,
                    0,
                    DEFAULT_H2_GRID_POINTS,
                    radial,
                    polar,
                    256,
                    8,
                    250,
                    int(method.startswith("pbe")),
                    0,
                    0,
                )
                shapes = (ctypes.c_uint64 * 51)(*(item * 3))
                values = (ctypes.c_uint64 * 63)()
                self.assertEqual(query(shapes, len(shapes), 0, values, len(values)), 0)
                self.assertEqual(plan["resident_bytes"]["pageable"], values[12])
                self.assertEqual(plan["peak_bytes"]["host"], values[14])
                self.assertEqual(plan["item_inventory"]["retained"] * 3, values[12])
                for budget, status in ((values[14], 0), (values[14] - 1, 2)):
                    bounded = self.resources(
                        "--method",
                        method,
                        "--batch",
                        "3",
                        "--max-iterations",
                        "250",
                        "--host-bytes",
                        str(budget),
                    )
                    self.assertEqual(bounded.returncode, status, bounded.stderr)

    def test_named_d4_cli_adds_native_correction_owners(self) -> None:
        """Shape-only queries add retained D4 storage and preserve every cap.

        CUDA electronic leaves use the existing host-only interposer; the D4
        query is the real CPU-library implementation and must not probe a GPU.
        """

        class Diagnostic(ctypes.Structure):
            _fields_ = (
                [(name, ctypes.c_uint32) for name in ("struct_size", "abi_version")]
                + [(name, ctypes.c_int32) for name in ("backend", "profile")]
                + [
                    (name, ctypes.c_uint64)
                    for name in (
                        "plan_host_bytes",
                        "execution_host_bytes",
                        "device_bytes",
                        "table_bytes",
                        "workspace_bytes",
                        "maximum_bytes",
                        "total_atoms",
                    )
                ]
                + [
                    (name, ctypes.c_uint32)
                    for name in (
                        "system_count",
                        "maximum_atoms",
                        "worker_blocks",
                        "workspace_slots",
                    )
                ]
                + [
                    (name, ctypes.c_uint64)
                    for name in (
                        "execution_count",
                        "unchanged_geometry_replays",
                        "changed_geometry_replays",
                        "coordinate_h2d_bytes",
                        "kernel_launches",
                    )
                ]
                + [("atm_enabled", ctypes.c_int32)]
            )

        self._check_named_correction_inventory(
            "generativeqc_ks_d4_resource_query_v1", Diagnostic, "pbe-d4(bj-eeq-atm)"
        )
        for hybrid in ("pbe0", "b3lyp"):
            with self.subTest(hybrid=hybrid):
                self._check_named_correction_inventory(
                    "generativeqc_ks_d4_resource_query_v1",
                    Diagnostic,
                    f"{hybrid}-d4(bj-eeq-atm)",
                    electronic_method=hybrid,
                    backends=("cpu",),
                )

    def test_named_d3_cli_adds_native_correction_owners(self) -> None:
        """Both D3 damping programs consume the real per-item native inventory."""

        class Diagnostic(ctypes.Structure):
            _fields_ = (
                [(name, ctypes.c_uint32) for name in ("struct_size", "abi_version")]
                + [("backend", ctypes.c_int32)]
                + [
                    (name, ctypes.c_uint64)
                    for name in (
                        "plan_host_bytes",
                        "execution_host_bytes",
                        "device_bytes",
                        "table_bytes",
                        "workspace_bytes",
                        "maximum_bytes",
                        "total_atoms",
                    )
                ]
                + [
                    (name, ctypes.c_uint32)
                    for name in ("system_count", "maximum_atoms")
                ]
            )

        for prefix in ("pbe-d3(bj)", "pbe-d3(0)"):
            self._check_named_correction_inventory(
                "generativeqc_ks_d3_resource_query_v1", Diagnostic, prefix
            )
        self._check_named_correction_inventory(
            "generativeqc_ks_d3_resource_query_v1",
            Diagnostic,
            "pbe0-d3(bj)",
            electronic_method="pbe0",
            backends=("cpu",),
            spins=("rks",),
        )

    def _check_named_correction_inventory(
        self,
        query_name: str,
        Diagnostic: type[ctypes.Structure],
        prefix: str,
        *,
        electronic_method: str = "pbe",
        backends: tuple[str, ...] = ("cpu", "cuda"),
        spins: tuple[str, ...] = ("rks", "uks"),
    ) -> None:
        """Compare whole CLI capacities and exact/below gates to the public owner."""
        self.env.pop("LD_PRELOAD", None)
        library = ctypes.CDLL(str(cli_library_path()))
        query = getattr(library, query_name)
        query.argtypes = [
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
            ctypes.POINTER(Diagnostic),
        ]
        query.restype = ctypes.c_int
        abi_version = library.generativeqc_get_abi_version()
        for backend in backends:
            if backend == "cuda":
                if sys.platform != "linux":
                    continue
                self.env["LD_PRELOAD"] = str(PROFILE_PROBE)
            for spin in spins:
                for batch in (1, 3):
                    with self.subTest(backend=backend, spin=spin, batch=batch):
                        common = ("--backend", backend, "--batch", str(batch))
                        electronic = self.resources(
                            "--method", f"{electronic_method}-{spin}", *common
                        )
                        self.assertEqual(electronic.returncode, 0, electronic.stderr)
                        base = json.loads(electronic.stdout)
                        method = f"{prefix}-{spin}"
                        result = self.resources("--method", method, *common)
                        self.assertEqual(result.returncode, 0, result.stderr)
                        plan = json.loads(result.stdout)
                        receipt = Diagnostic(ctypes.sizeof(Diagnostic), abi_version)
                        self.assertEqual(
                            query(
                                backend == "cuda",
                                (ctypes.c_uint32 * batch)(*([2] * batch)),
                                batch,
                                ctypes.byref(receipt),
                            ),
                            0,
                        )
                        for key in (
                            "plan_host_bytes",
                            "execution_host_bytes",
                            "device_bytes",
                            "table_bytes",
                            "workspace_bytes",
                        ):
                            self.assertEqual(
                                plan["correction_inventory"][key], getattr(receipt, key)
                            )
                        host_delta = (
                            receipt.plan_host_bytes + receipt.execution_host_bytes
                        )
                        self.assertEqual(
                            plan["peak_bytes"]["host"],
                            base["peak_bytes"]["host"] + host_delta,
                        )
                        self.assertEqual(
                            plan["resident_bytes"]["pageable"],
                            base["resident_bytes"]["pageable"] + host_delta,
                        )
                        self.assertEqual(
                            plan["peak_bytes"]["device"],
                            base["peak_bytes"]["device"] + receipt.device_bytes,
                        )
                        self.assertEqual(plan["item_inventory"], base["item_inventory"])
                        for flag, required in (
                            ("--host-bytes", plan["peak_bytes"]["host"]),
                            ("--device-bytes", plan["peak_bytes"]["device"]),
                            ("--dispersion-memory-bytes", receipt.maximum_bytes),
                        ):
                            for delta in (0, -1) if required else (0,):
                                bounded = self.resources(
                                    "--method",
                                    method,
                                    *common,
                                    flag,
                                    str(required + delta),
                                )
                                self.assertEqual(
                                    bounded.returncode,
                                    0 if delta == 0 else 2,
                                    bounded.stderr,
                                )
                                self.assertEqual(
                                    json.loads(bounded.stdout)["status"],
                                    "feasible" if delta == 0 else "infeasible",
                                )

    def test_named_d4_inventory_keeps_electronic_and_composite_boundaries(self) -> None:
        default_3c = self.resources("--method", "r2scan-3c-rks")
        self.assertEqual(default_3c.returncode, 0, default_3c.stderr)
        plan = json.loads(default_3c.stdout)
        self.assertEqual(plan["status"], "feasible")
        self.assertEqual(
            plan["correction_inventory"]["owner"], "native-ks-r2scan3c-layout-v1"
        )

        for method, extra in (
            ("pbe0-d4(bj-eeq-atm)-rks", ("--backend", "cuda")),
            ("pbe0-d4(bj-eeq-atm)-rks", ("--density-fitting", "cpu")),
            ("b3lyp-d4(bj-eeq-atm)-rks", ("--property", "hessian")),
            (
                "b3lyp-d4(bj-eeq-atm)-rks",
                (
                    "--representation",
                    "spherical",
                    "--cpu-packed-eri-budget-bytes",
                    "48",
                ),
            ),
            ("r2scan-3c-rks", ("--cpu-packed-eri-budget-bytes", "48")),
            ("pbe-d4-rks", ()),
            ("pbe-d4(bj-eeq-atm)-rks", ("--backend", "cuda", "--forces")),
            ("pbe-d4(bj-eeq-atm)-rks", ("--density-fitting", "cpu")),
        ):
            with self.subTest(method=method, extra=extra):
                result = self.resources("--method", method, *extra)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertEqual(json.loads(result.stdout)["status"], "unsupported")

        iodine = self.root / "iodine.xyz"
        iodine.write_text("2\nScalar ECP refusal\nI 0 0 0\nI 0 0 2.7\n")
        basis = SOURCE / "tests/data/conventional_ecp_cbs/native_basis_dz.json"
        result = self.cli(
            "resources",
            str(iodine),
            "--method",
            "b3lyp-d4(bj-eeq-atm)-rks",
            "--basis",
            str(basis),
        )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertTrue(result.stdout, result.stderr)
        plan = json.loads(result.stdout)
        self.assertEqual(plan["status"], "unsupported")
        self.assertIn("requires an all-electron basis", plan["diagnostic"])

    def test_named_d3_inventory_keeps_electronic_and_force_boundaries(self) -> None:
        for method, extra in (
            ("pbe0-rks", ("--backend", "cuda")),
            ("pbe0-d3(bj)-rks", ("--backend", "cuda")),
            ("pbe0-d3(bj)-rks", ("--backend", "cuda", "--forces")),
            ("pbe0-d3(bj)-rks", ("--density-fitting", "cpu")),
            ("pbe0-d3(bj)-rks", ("--density-fitting", "cpu", "--forces")),
            ("pbe0-d3(0)-rks", ()),
            ("pbe0-d3(0)-rks", ("--forces",)),
            ("pbe-d3(0)-uks", ("--density-fitting", "cpu")),
        ):
            with self.subTest(method=method, extra=extra):
                result = self.resources("--method", method, *extra)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertEqual(json.loads(result.stdout)["status"], "unsupported")

    def test_named_d3_inventory_uses_native_budget_above_old_atom_limit(self) -> None:
        """Quote the correction above the old atom limit and refuse a short lease."""
        atoms = 4098
        geometry = self.root / "above-d3-domain.xyz"
        geometry.write_text(
            f"{atoms}\nshape-only budget fixture\n"
            + "".join(f"H {2 * index} 0 0\n" for index in range(atoms))
        )
        command = (
            "resources",
            str(geometry),
            "--units",
            "bohr",
            "--method",
            "pbe-d3(bj)-rks",
            "--basis",
            "sto-3g",
        )
        result = self.cli(*command)
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        correction = plan["correction_inventory"]
        self.assertEqual(correction["owner"], "native-ks-d3-layout-v1")
        required_bytes = correction["minimum_maximum_bytes"]
        self.assertGreater(required_bytes, 0)

        exact = self.cli(*command, "--dispersion-memory-bytes", str(required_bytes))
        self.assertEqual(exact.returncode, 0, exact.stderr)
        self.assertEqual(json.loads(exact.stdout)["correction_inventory"], correction)

        short = self.cli(*command, "--dispersion-memory-bytes", str(required_bytes - 1))
        self.assertEqual(short.returncode, 2, short.stderr)
        refused = json.loads(short.stdout)
        self.assertEqual(refused["status"], "infeasible")
        self.assertIn("dispersion memory budget", refused["diagnostic"])

    def test_cuda_ks_cli_uses_shared_native_host_fleet_without_gpu(self) -> None:
        """Synthetic device leaves retain both real native fleet owners."""
        if sys.platform != "linux":
            self.skipTest("host-only interposition fixture requires Linux")
        library = ctypes.CDLL(str(cli_library_path()))
        query = library.generativeqc_resource_ks_cuda_host_fleet_v1
        query.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
        ]
        query.restype = ctypes.c_int
        device_query = library.generativeqc_resource_ks_cuda_fleet_v1
        device_query.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
        ]
        device_query.restype = ctypes.c_int
        self.env["LD_PRELOAD"] = str(PROFILE_PROBE)
        for method in KS_INVENTORY_METHODS:
            for batch in (1, 3):
                with self.subTest(method=method, batch=batch):
                    arguments = (
                        "--backend",
                        "cuda",
                        "--method",
                        method,
                        "--batch",
                        str(batch),
                        "--max-iterations",
                        "250",
                    )
                    run = self.resources(*arguments)
                    self.assertEqual(run.returncode, 0, run.stderr)
                    plan = json.loads(run.stdout)
                    radial, polar, _ = plan["controls"]["grid"]
                    item = (
                        2,
                        2,
                        2,
                        2,
                        6,
                        2 if method.endswith("uks") else 1,
                        0,
                        0,
                        DEFAULT_H2_GRID_POINTS,
                        radial,
                        polar,
                        256,
                        8,
                        250,
                        int(method.startswith("pbe")),
                        0,
                        0,
                        0,
                    )
                    shapes = (ctypes.c_uint64 * (18 * batch))(*(item * batch))
                    values = (ctypes.c_uint64 * (15 + 16 * batch))()
                    self.assertEqual(
                        query(shapes, len(shapes), 0, 0, values, len(values)), 0
                    )
                    self.assertEqual(
                        plan["host_fleet_composition"], "native-declared-capacity"
                    )
                    self.assertEqual(plan["resident_bytes"]["pageable"], values[12])
                    self.assertEqual(plan["peak_bytes"]["host"], values[14])
                    self.assertEqual(
                        plan["item_inventory"]["retained"] * batch, values[12]
                    )
                    self.assertEqual(
                        plan["item_inventory"]["matrix_binding_host"], 16 << 10
                    )
                    self.assertEqual(
                        plan["item_inventory"]["structured_binding_host"], 32 << 10
                    )
                    self.assertEqual(plan["item_inventory"]["ao_grid_cache"], 0)
                    device_item = (2, 2, 2, 6, 11, 13, 17, 19, 23, 0, 1, 0, 0)
                    device_shapes = (ctypes.c_uint64 * (13 * batch))(
                        *(device_item * batch)
                    )
                    device_values = (ctypes.c_uint64 * (9 + 6 * batch))()
                    self.assertEqual(
                        device_query(
                            device_shapes,
                            len(device_shapes),
                            device_values,
                            len(device_values),
                        ),
                        0,
                    )
                    self.assertEqual(
                        plan["device_fleet_composition"], "native-declared-capacity"
                    )
                    self.assertEqual(plan["peak_bytes"]["device"], device_values[7])
                    self.assertEqual(
                        plan["resident_bytes"]["device:0"],
                        device_values[7] - device_values[4],
                    )
                    self.assertEqual(
                        plan["device_inventory"]["setup"], device_values[12]
                    )
                    for capacity, status in (
                        (device_values[7], 0),
                        (device_values[7] - 1, 2),
                    ):
                        bounded = self.resources(
                            *arguments, "--device-bytes", str(capacity)
                        )
                        self.assertEqual(bounded.returncode, status, bounded.stderr)
                    peak = values[14]
                    for capacity, status in ((peak, 0), (peak - 1, 2)):
                        bounded = self.resources(
                            *arguments, "--host-bytes", str(capacity)
                        )
                        self.assertEqual(bounded.returncode, status, bounded.stderr)
                    allowance = 384 << 20
                    self.assertEqual(
                        query(shapes, len(shapes), allowance, 0, values, len(values)), 0
                    )
                    self.assertEqual(values[14], peak + allowance)
                    self.assertEqual(
                        values[12], plan["resident_bytes"]["pageable"] + allowance
                    )

    def test_cpu_ks_cli_uses_shared_native_host_inventory(self) -> None:
        """The Python-free command exposes each authoritative host owner."""
        library = ctypes.CDLL(str(cli_library_path()))
        query = library.generativeqc_resource_ks_cpu_host_v1
        query.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
        ]
        query.restype = ctypes.c_int
        for method in KS_INVENTORY_METHODS:
            with self.subTest(method=method):
                run = self.resources("--method", method)
                self.assertEqual(run.returncode, 0, run.stderr)
                plan = json.loads(run.stdout)
                radial, polar, _ = plan["controls"]["grid"]
                shape = (ctypes.c_uint64 * 17)(
                    2,
                    2,
                    2,
                    2,
                    6,
                    2 if method.endswith("uks") else 1,
                    0,
                    0,
                    DEFAULT_H2_GRID_POINTS,
                    radial,
                    polar,
                    256,
                    8,
                    100,
                    int(method.startswith("pbe")),
                    0,
                    0,
                )
                values = (ctypes.c_uint64 * 16)()
                self.assertEqual(query(shape, 17, values, 16), 0)
                self.assertEqual(plan["item_inventory"]["retained"], values[13])
                self.assertEqual(plan["item_inventory"]["setup_workspace"], values[14])
                self.assertEqual(plan["item_inventory"]["scf_workspace"], values[15])
                self.assertEqual(plan["item_inventory"]["ao_grid_cache"], values[12])
                peak = plan["peak_bytes"]["host"]
                self.assertEqual(
                    self.resources(
                        "--method", method, "--host-bytes", str(peak)
                    ).returncode,
                    0,
                )
                self.assertEqual(
                    self.resources(
                        "--method", method, "--host-bytes", str(peak - 1)
                    ).returncode,
                    2,
                )

    def assert_incremental_inventory_unsupported(
        self, result: subprocess.CompletedProcess[str]
    ) -> None:
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(result.stderr, "")
        plan = json.loads(result.stdout)
        self.assertEqual(plan["status"], "unsupported")
        self.assertIn("incremental Direct-J/K resource inventory", plan["diagnostic"])
        self.assertIn("anchor/delta storage", plan["diagnostic"])
        self.assertIn("closure history", plan["diagnostic"])
        for selector in INCREMENTAL_SELECTORS:
            self.assertIn(selector, plan["diagnostic"])
        self.assertEqual(plan["peak_bytes"], {})
        self.assertEqual(plan["resident_bytes"], {})
        self.assertNotIn("orbital", plan)
        self.assertNotIn("item_inventory", plan)
        identity = plan.pop("identity")
        self.assertEqual(identity, digest(plan))

    def test_ks_incremental_inventory_rejects_either_enabled_selector(self) -> None:
        for method in KS_INVENTORY_METHODS:
            for backend in ("cpu", "cuda"):
                for selector in INCREMENTAL_SELECTORS:
                    for value in ("1", "on"):
                        with self.subTest(
                            method=method,
                            backend=backend,
                            selector=selector,
                            value=value,
                        ):
                            for name in INCREMENTAL_SELECTORS:
                                self.env.pop(name, None)
                            self.env[selector] = value
                            result = self.resources(
                                "--method", method, "--backend", backend
                            )
                            self.assert_incremental_inventory_unsupported(result)

    def test_ks_incremental_inventory_combines_valid_selectors_with_or(self) -> None:
        generic, legacy = INCREMENTAL_SELECTORS
        for first, second in (("off", "on"), ("on", "off"), ("1", "1")):
            with self.subTest(generic=first, legacy=second):
                self.env.update({generic: first, legacy: second})
                self.assert_incremental_inventory_unsupported(
                    self.resources("--method", "pbe-uks")
                )

    def test_ks_incremental_inventory_validates_both_selectors_eagerly(self) -> None:
        for selector in INCREMENTAL_SELECTORS:
            other = next(name for name in INCREMENTAL_SELECTORS if name != selector)
            for value in ("", "false", "true", "ON", "OFF", "1 ", " on", "0.0", "2"):
                for other_value in (None, "on"):
                    with self.subTest(
                        selector=selector, value=value, other_value=other_value
                    ):
                        self.env.pop(other, None)
                        if other_value is not None:
                            self.env[other] = other_value
                        self.env[selector] = value
                        result = self.resources("--method", "pbe-uks")
                        self.assertEqual(result.returncode, 2, result.stderr)
                        self.assertEqual(result.stdout, "")
                        self.assertIn(
                            f"{selector} must be 0/off or 1/on", result.stderr
                        )

    def test_ks_disabled_incremental_controls_preserve_plan_bytes(self) -> None:
        generic, legacy = INCREMENTAL_SELECTORS
        for method in KS_INVENTORY_METHODS:
            for backend in ("cpu", "cuda"):
                for name in INCREMENTAL_SELECTORS:
                    self.env.pop(name, None)
                arguments = ("--method", method, "--backend", backend)
                baseline = self.resources(*arguments)
                if backend == "cpu":
                    self.assertEqual(baseline.returncode, 0, baseline.stderr)
                for first in (None, "0", "off"):
                    for second in (None, "0", "off"):
                        with self.subTest(
                            method=method, backend=backend, generic=first, legacy=second
                        ):
                            for name, value in ((generic, first), (legacy, second)):
                                self.env.pop(name, None)
                                if value is not None:
                                    self.env[name] = value
                            result = self.resources(*arguments)
                            self.assertEqual(result.returncode, baseline.returncode)
                            self.assertEqual(result.stdout, baseline.stdout)
                            self.assertEqual(result.stderr, baseline.stderr)

    def test_ks_incremental_inventory_does_not_parse_tuning_suffixes(self) -> None:
        arguments = ("--method", "pbe-uks")
        baseline = self.resources(*arguments)
        self.assertEqual(baseline.returncode, 0, baseline.stderr)
        for selector in INCREMENTAL_SELECTORS:
            self.env[f"{selector}_REBUILD_INTERVAL"] = "not-an-unsigned-integer"
            self.env[f"{selector}_DENSITY_RMS_THRESHOLD"] = "nan"
            self.env[selector] = "off"
        inactive = self.resources(*arguments)
        self.assertEqual(inactive.returncode, baseline.returncode)
        self.assertEqual(inactive.stdout, baseline.stdout)
        self.assertEqual(inactive.stderr, baseline.stderr)
        for selector in INCREMENTAL_SELECTORS:
            with self.subTest(selector=selector):
                self.env[selector] = "on"
                self.assert_incremental_inventory_unsupported(
                    self.resources(*arguments)
                )
                self.env[selector] = "off"

    def test_ks_incremental_inventory_rejects_before_basis_and_other_gates(
        self,
    ) -> None:
        self.env[INCREMENTAL_SELECTORS[0]] = "on"
        for backend in ("cpu", "cuda"):
            for extra in (
                (),
                ("--host-bytes", "0", "--max-iterations", "1"),
                ("--precision", "auto"),
                ("--forces",),
                ("--density-fitting", "cpu"),
                ("--basis", str(self.root / "missing-basis.json")),
            ):
                with self.subTest(backend=backend, extra=extra):
                    self.assert_incremental_inventory_unsupported(
                        self.resources(
                            "--method", "pbe-uks", "--backend", backend, *extra
                        )
                    )

    def test_hf_inventory_ignores_ks_incremental_controls(self) -> None:
        for method in ("rhf", "uhf"):
            for selector in INCREMENTAL_SELECTORS:
                self.env.pop(selector, None)
            arguments = ("--method", method)
            baseline = self.resources(*arguments)
            self.assertEqual(baseline.returncode, 0, baseline.stderr)
            for value in ("on", "1", "false", ""):
                with self.subTest(method=method, value=value):
                    for selector in INCREMENTAL_SELECTORS:
                        self.env[selector] = value
                    result = self.resources(*arguments)
                    self.assertEqual(result.returncode, baseline.returncode)
                    self.assertEqual(result.stdout, baseline.stdout)
                    self.assertEqual(result.stderr, baseline.stderr)

    def test_registered_ks_inventory_uses_native_execution_grid(self) -> None:
        for method in ("lda-rks", "pbe-rks", "lda-uks", "pbe-uks"):
            for backend in ("cpu", "cuda"):
                with self.subTest(method=method, backend=backend):
                    result = self.resources("--method", method, "--backend", backend)
                    self.assertIn(result.returncode, (0, 2), result.stderr)
                    if backend == "cpu":
                        self.assertEqual(result.returncode, 0, result.stderr)
                    plan = json.loads(result.stdout)
                    self.assertEqual(plan["controls"]["grid_version"], 4)
                    self.assertEqual(plan["controls"]["grid"], [3, 0, 0])
                    if method == "pbe-rks" and backend == "cpu":
                        # Eligible restricted GGA retains 32 bytes per point/AO.
                        grid_cache = 32 * DEFAULT_H2_GRID_POINTS * 2
                        self.assertGreaterEqual(
                            plan["item_inventory"]["scf_workspace"], grid_cache
                        )

    def test_invalid_resource_controls_fail_before_output(self) -> None:
        for arguments in (
            ("--host-bytes", "-1"),
            ("--device-bytes", str(2**63)),
            ("--headroom-fraction", "nan"),
            ("--headroom-fraction", "1"),
            ("--batch", "0"),
            ("--batch", "100001"),
            ("--multiplicity", "2"),
            ("--diis-history", "-1"),
        ):
            result = self.resources(*arguments)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertEqual(result.stdout, "")

    def test_zero_diis_history_uses_the_native_default_in_resource_planning(
        self,
    ) -> None:
        baseline = self.resources()
        default_sentinel = self.resources("--diis-history", "0")
        self.assertEqual(baseline.returncode, 0, baseline.stderr)
        self.assertEqual(default_sentinel.stdout, baseline.stdout)
        self.assertEqual(
            json.loads(default_sentinel.stdout)["controls"]["diis_history"], 8
        )

    def test_all_registered_correlated_selectors_reach_native_execution(self) -> None:
        for method, reference in (
            ("mp2", -1.129872195222),
            ("rccsd", -1.137275943783),
            ("rccsd(t)", -1.137275943783),
        ):
            run = self.cli(
                "run",
                str(SOURCE / "tests/data/h2_bohr.xyz"),
                "--units",
                "bohr",
                "--method",
                method,
                "--json",
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertAlmostEqual(
                json.loads(run.stdout)["energy_hartree"], reference, places=9
            )
        invalid = self.cli(
            "run",
            str(SOURCE / "tests/data/h2_bohr.xyz"),
            "--method",
            "mp2",
            "--screening-tolerance",
            "1e-14",
        )
        self.assertEqual(invalid.returncode, 2)
        self.assertIn(
            "unscreened",
            invalid.stderr.replace("--screening-tolerance 0", "unscreened"),
        )

    def test_bulk_libxc_discovery_aliases_and_cpu_execution(self) -> None:
        sys.path.insert(0, str(SOURCE / "python"))
        from generativeqc_compiler.method.bulk_ks import resolve_bulk_ks

        listing = self.cli("methods", "--json", "--libxc")
        self.assertEqual(listing.returncode, 0, listing.stderr)
        table = {entry["name"]: entry for entry in json.loads(listing.stdout)}
        self.assertEqual(table["libxc:gga_x_apbe"]["aliases"], ["libxc-rks:gga_x_apbe"])
        self.assertTrue(table["libxc-uks:gga_x_apbe"]["cuda"])
        # Exercise both numerical domains through the installed-style process
        # with no interpreter/toolchain on PATH. GGA alone cannot catch a stale
        # generic domain on a density-only LDA catalog entry.
        for functional in ("LDA_C_CHACHIYO", "GGA_X_APBE", "MGGA_X_LTA"):
            energies = []
            for prefix in ("libxc:", "LIBXC-RKS:", "libxc-uks:"):
                with self.subTest(functional=functional, prefix=prefix):
                    result = self.cli(
                        "run",
                        str(SOURCE / "tests/data/h2_bohr.xyz"),
                        "--units",
                        "bohr",
                        "--method",
                        prefix + functional,
                        "--json",
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    payload = json.loads(result.stdout)
                    spin = "polarized" if "uks" in prefix else "unpolarized"
                    self.assertEqual(
                        payload["method_ir_identity"],
                        resolve_bulk_ks(functional, spin=spin).method.identity,
                    )
                    self.assertTrue(math.isfinite(payload["energy_hartree"]))
                    energies.append(payload["energy_hartree"])
            self.assertEqual(len(energies), 3)
            self.assertAlmostEqual(energies[0], energies[1], places=12)
            self.assertAlmostEqual(energies[0], energies[2], places=8)
        # CUDA is now catalog-representable. Linked-provider and real-device
        # admission are checked by the scheduled installed-CUDA qualification,
        # not this Python-free host test (which must never initialize a GPU).

    def test_profile_validate_and_zip_export_preserve_python_identity(self) -> None:
        directory = self.bundle()
        original = json.loads((directory / "profile.json").read_text())
        run = self.cli("profile", "validate", str(directory))
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(run.stdout)["identity"], digest(original))
        archive = self.root / "export.zip"
        run = self.cli("profile", "export", str(directory), str(archive))
        self.assertEqual(run.returncode, 0, run.stderr)
        with zipfile.ZipFile(archive) as exported:
            self.assertEqual(
                set(exported.namelist()),
                {
                    "profile.json",
                    "libgenerativeqc.so",
                    "manifest.json",
                    "evidence.json",
                },
            )
            for name in exported.namelist():
                self.assertEqual(exported.read(name), (directory / name).read_bytes())

    def test_tampered_ungated_and_foreign_evidence_fail_closed(self) -> None:
        directory = self.bundle()
        original = json.loads((directory / "profile.json").read_text())
        for mutation in ("schedule", "gate", "policy", "source", "array"):
            profile = copy.deepcopy(original)
            if mutation == "schedule":
                profile["kernels"][0]["schedule"]["block_threads"] = 64
            if mutation == "gate":
                profile["kernels"][0]["gates"]["endpoint"] = "fail"
            if mutation == "policy":
                profile["identity"]["policy"]["precision"] = "fp32"
            if mutation == "source":
                profile["kernels"][0]["source_hash"] = "z" * 64
            if mutation == "array":
                profile["kernels"] = {}
            (directory / "profile.json").write_text(json.dumps(profile))
            self.assertNotEqual(
                self.cli("profile", "validate", str(directory)).returncode, 0
            )
        (directory / "profile.json").write_text(json.dumps(original))
        (directory / "libgenerativeqc.so").write_bytes(b"tampered")
        self.assertNotEqual(
            self.cli("profile", "validate", str(directory)).returncode, 0
        )

    def test_artifact_digests_require_exact_strings(self) -> None:
        directory = self.bundle()
        original = json.loads((directory / "profile.json").read_text())
        for digest_value in (None, 0, True, [], {}, "0" * 64):
            with self.subTest(digest=digest_value):
                profile = copy.deepcopy(original)
                profile["artifacts"]["libgenerativeqc.so"] = digest_value
                (directory / "profile.json").write_text(json.dumps(profile))
                result = self.cli("profile", "validate", str(directory))
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")

    def test_archive_traversal_duplicates_and_failed_install_preserve_index(
        self,
    ) -> None:
        cache = self.root / "cache"
        cache.mkdir()
        active = cache / "active.json"
        active.write_text('{"keep":"previous"}')
        for entries in (
            ("../escape",),
            ("profile.json", "profile.json"),
            ("profile.json",),
        ):
            archive = self.root / "bad.zip"
            with zipfile.ZipFile(archive, "w") as output:
                for name in entries:
                    output.writestr(name, "{}")
            result = self.cli("profile", "install", str(archive))
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(json.loads(active.read_text()), {"keep": "previous"})
            self.assertFalse((self.root / "escape").exists())
        self.assertFalse(list(cache.glob(".gqc-profile-*")))

    def test_profile_argument_validation_and_diagnostics(self) -> None:
        for arguments in (
            ("profile", "export"),
            ("profile", "install"),
            ("profile", "validate"),
            ("profile", "diagnose", "extra"),
        ):
            self.assertEqual(self.cli(*arguments).returncode, 2)
        result = self.cli("profile", "diagnose")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("rejected", json.loads(result.stdout))

    def test_install_select_reexecute_and_clear_with_host_only_identity_stub(
        self,
    ) -> None:
        if sys.platform != "linux":
            self.skipTest("native loader selection is Linux-specific")
        directory = self.bundle()
        (directory / "libgenerativeqc.so").write_bytes(PROFILE_PROBE.read_bytes())
        profile = json.loads((directory / "profile.json").read_text())
        device = profile["identity"]["device"]
        for field in (
            "warp_size",
            "maximum_threads_per_block",
            "maximum_threads_per_sm",
            "maximum_blocks_per_sm",
            "registers_per_sm",
            "maximum_registers_per_thread",
            "sm_count",
            "shared_memory_per_block",
            "shared_memory_per_block_optin",
            "shared_memory_per_sm",
        ):
            device[field] = 0
        device["toolkit_version"] = 12090
        version = self.cli("--version").stdout
        profile["identity"]["native_abi"] = int(version.split("ABI ")[1].split(")")[0])
        profile["identity"]["host"] = {
            "system": platform.system(),
            "machine": platform.machine(),
            "libc": list(platform.libc_ver()),
        }
        self.write_profile(directory, profile)
        self.env["LD_PRELOAD"] = str(PROFILE_PROBE)
        self.env.pop("GENERATIVEQC_PROFILE")
        archive = self.root / "mock-profile.zip"
        self.assertEqual(
            self.cli("profile", "export", str(directory), str(archive)).returncode, 0
        )
        installed = self.cli("profile", "install", str(archive))
        self.assertEqual(installed.returncode, 0, installed.stderr)
        destination = Path(installed.stdout.strip())
        self.assertEqual(destination.name, digest(profile))
        active = self.root / "cache/active.json"
        self.assertEqual(
            json.loads(active.read_text()),
            {digest(profile["identity"]): digest(profile)},
        )
        diagnosis = self.cli("profile", "diagnose")
        self.assertEqual(
            json.loads(diagnosis.stdout)["source"], "local", diagnosis.stderr
        )
        replay = self.cli(
            "run",
            str(self.root / "missing.xyz"),
            "--method",
            "rhf",
            "--backend",
            "cuda",
            "--units",
            "bohr",
            "--json",
        )
        # The stub selects an actual binary but cannot execute CUDA in this CPU
        # fixture. Successful loader selection must not recurse or fake results.
        self.assertNotEqual(replay.returncode, 0)
        self.assertNotIn("after native re-execution", replay.stderr)
        self.assertIn("cannot open XYZ", replay.stderr)
        self.assertEqual(replay.stdout, "")
        repeated = self.cli("profile", "install", str(archive))
        self.assertEqual(repeated.returncode, 0, repeated.stderr)
        self.assertEqual(self.cli("profile", "clear").returncode, 0)
        self.assertEqual(json.loads(active.read_text()), {})
        self.assertTrue((destination / "libgenerativeqc.so").exists())

    def test_canonical_local_basis_checksum_representation_and_decimal_expansion(
        self,
    ) -> None:
        basis = {
            "schema": "generativeqc.basis",
            "schema_version": 1,
            "name": "test-STO3G",
            "representation": "spherical",
            "exponent_units": "bohr^-2",
            "normalization": "normalized-primitives; native-normalized-contractions",
            "ordering": "CCA-cartesian; libcint-real-spherical",
            "provenance": {
                "source": "synthetic test",
                "version": "1",
                "license": "CC0",
                "checksum": "c" * 64,
            },
            "elements": [
                {
                    "atomic_number": 1,
                    "nuclear_charge": 1,
                    "ecp_core_electrons": 0,
                    "ecp_data": None,
                    "shells": [
                        {
                            "angular_momentum": 0,
                            "source_group": 0,
                            "exponents": ["3.425250914", "0.6239137298", "0.168855404"],
                            "coefficients": [
                                ["0.1543289673", "0.5353281423", "0.4446345422"]
                            ],
                        }
                    ],
                }
            ],
        }
        basis["checksum"] = digest(basis)
        path = self.root / 'Mixed Case_"local".json'
        path.write_text(json.dumps(basis))
        run = self.cli(
            "run",
            str(SOURCE / "tests/data/h2_bohr.xyz"),
            "--method",
            "rhf",
            "--basis",
            str(path),
            "--units",
            "bohr",
            "--json",
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        result = json.loads(run.stdout)
        self.assertEqual(result["basis"], str(path))
        self.assertEqual(result["basis_identity"], basis["checksum"])
        self.assertEqual(result["representation"], "spherical")
        self.assertAlmostEqual(result["energy_hartree"], -1.116714325063, places=9)
        conflicting = self.resources(
            "--basis", str(path), "--representation", "cartesian"
        )
        self.assertEqual(conflicting.returncode, 2)
        auxiliary = self.resources(
            "--representation",
            "cartesian",
            "--density-fitting",
            "cpu",
            "--auxiliary-basis",
            str(path),
        )
        self.assertEqual(auxiliary.returncode, 0, auxiliary.stderr)
        native_auxiliary = self.cli(
            "run",
            str(SOURCE / "tests/data/h2_bohr.xyz"),
            "--units",
            "bohr",
            "--method",
            "rhf",
            "--representation",
            "cartesian",
            "--density-fitting",
            "cpu",
            "--auxiliary-basis",
            str(path),
            "--json",
        )
        self.assertEqual(native_auxiliary.returncode, 0, native_auxiliary.stderr)
        basis["elements"][0]["shells"][0]["exponents"][0] = "8"
        path.write_text(json.dumps(basis))
        self.assertNotEqual(self.resources("--basis", str(path)).returncode, 0)

    def test_retired_autotune_aliases_are_not_runtime_commands(self) -> None:
        for arguments in (
            ("autotune", "unused.xyz"),
            ("autotune", "--show-profile"),
            ("autotune", "--clear-profile"),
        ):
            result = self.cli(*arguments)
            self.assertEqual(result.returncode, 2)
            self.assertIn("generativeqc-tune", result.stderr)
            self.assertEqual(result.stdout, "")
        # Profile administration remains natively available without Python.
        result = self.cli("profile", "show")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_native_resources_reject_unqualified_hybrid_and_correlated_domains(
        self,
    ) -> None:
        for method, extra in (
            ("b3lyp-rks", ("--backend", "cuda")),
            ("b3lyp-d3(bj)-uks", ("--density-fitting", "cpu")),
            ("b3lyp-d4(bj-eeq-atm)-rks", ("--backend", "cuda")),
            ("pbe0-uks", ("--density-fitting", "auto")),
            ("b3lyp-uks", ("--density-fitting", "cpu")),
            ("rccsd", ()),
        ):
            with self.subTest(method=method, extra=extra):
                result = self.resources("--method", method, *extra)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertEqual(json.loads(result.stdout)["status"], "unsupported")

    def test_scalar_ecp_analytic_energy_forces_and_metadata_validation(self) -> None:
        # Keep this native-only contract runnable without Python packages.
        potential = [
            {
                "ecp_type": "scalar_ecp",
                "angular_momentum": [0],
                "r_exponents": [2],
                "gaussian_exponents": ["1"],
                "coefficients": [["0"]],
            }
        ]
        record = {
            "schema": "generativeqc.basis",
            "schema_version": 1,
            "name": "analytic-He-ECP",
            "representation": "cartesian",
            "exponent_units": "bohr^-2",
            "normalization": "normalized-primitives; native-normalized-contractions",
            "ordering": "CCA-cartesian; libcint-real-spherical",
            "provenance": {
                "source": "synthetic",
                "version": "1",
                "license": "CC0",
                "checksum": "c" * 64,
            },
            "elements": [
                {
                    "atomic_number": 2,
                    "nuclear_charge": 2,
                    "ecp_core_electrons": 1,
                    "ecp_data": canonical(potential),
                    "shells": [
                        {
                            "angular_momentum": 0,
                            "source_group": 0,
                            "exponents": ["1E0"],
                            "coefficients": [["1E0"]],
                        }
                    ],
                }
            ],
        }
        record["checksum"] = digest(record)
        path = self.root / "ecp.json"
        path.write_text(canonical(record))
        molecule = self.root / "he.xyz"
        molecule.write_text("1\nanalytic ECP\nHe 0 0 0\n")
        flags = (
            str(molecule),
            "--method",
            "uhf",
            "--multiplicity",
            "2",
            "--basis",
            str(path),
        )
        run = self.cli("run", *flags, "--forces", "--json")
        self.assertEqual(run.returncode, 0, run.stderr)
        payload = json.loads(run.stdout)
        # Normalized alpha=1 Gaussian, effective charge one, zero local potential.
        self.assertAlmostEqual(
            payload["energy_hartree"], 1.5 - math.sqrt(8 / math.pi), places=10
        )
        self.assertEqual(payload["forces_hartree_per_bohr"], [[0.0, 0.0, 0.0]])
        planned = self.cli("resources", *flags)
        self.assertEqual(planned.returncode, 0, planned.stderr)
        ecp_plan = json.loads(planned.stdout)
        self.assertGreater(ecp_plan["ecp_workspace"], 0)
        ecp_peak = ecp_plan["peak_bytes"]["host"]
        short_ecp = self.cli("run", *flags, "--host-bytes", str(ecp_peak - 1), "--json")
        self.assertNotEqual(short_ecp.returncode, 0)
        self.assertEqual(short_ecp.stdout, "")
        capped = self.cli(
            "run", *flags, "--forces", "--host-bytes", str(ecp_peak), "--json"
        )
        self.assertEqual(capped.returncode, 0, capped.stderr)
        capped_payload = json.loads(capped.stdout)
        self.assertAlmostEqual(
            capped_payload["energy_hartree"], payload["energy_hartree"], places=12
        )
        self.assertEqual(capped_payload["forces_hartree_per_bohr"], [[0.0, 0.0, 0.0]])
        self.assertEqual(
            capped_payload["resource_admission"],
            {
                "modeled_host_peak_bytes": ecp_peak,
                "effective_host_limit_bytes": ecp_peak,
                "owner": "native-cpu-hf-host-lease-v1",
            },
        )

        # The same basis has an analytically solvable two-electron singlet at
        # charge -1. Its ECP disables the automatic seed, not the target RHF.
        singlet = (
            str(molecule),
            "--method",
            "rhf",
            "--charge",
            "-1",
            "--basis",
            str(path),
        )
        core_plan = self.cli("resources", *singlet)
        self.assertEqual(core_plan.returncode, 0, core_plan.stderr)
        peak = json.loads(core_plan.stdout)["peak_bytes"]["host"]
        auto = (*singlet, "--initial-guess", "auto", "--host-bytes", str(peak))
        plan = self.cli("resources", *auto)
        self.assertEqual(plan.returncode, 0, plan.stderr)
        planned = json.loads(plan.stdout)
        self.assertEqual(planned["peak_bytes"]["host"], peak)
        inventory = planned["initial_guess_inventory"]
        self.assertEqual(inventory["resolved_kind"], "none")
        self.assertEqual(inventory["disposition"], "target_declined")
        for key in (
            "required_numeric_bytes",
            "fleet_seed_bytes",
            "serialized_workspace_bytes",
        ):
            self.assertEqual(inventory[key], 0)
        auto_run = self.cli("run", *auto, "--json")
        self.assertEqual(auto_run.returncode, 0, auto_run.stderr)
        result = json.loads(auto_run.stdout)
        self.assertEqual(
            result["initial_guess"],
            {"kind": "auto", "resolved_kind": "none", "outcome": "target_declined"},
        )
        self.assertAlmostEqual(
            result["energy_hartree"],
            2 * (1.5 - math.sqrt(8 / math.pi)) + 2 / math.sqrt(math.pi),
            places=10,
        )
        corrupted = copy.deepcopy(record)
        corrupted["elements"][0]["ecp_data"] = (
            '[{"ecp_type":"scalar_ecp","ecp_type":"scalar_ecp"}]'
        )
        corrupted.pop("checksum")
        corrupted["checksum"] = digest(corrupted)
        path.write_text(canonical(corrupted))
        self.assertIn("duplicate JSON key", self.cli("resources", *flags).stderr)

    def test_xyz_header_rejects_negative_wraparound_and_huge_count_without_oom(
        self,
    ) -> None:
        # Negative count must not wrap modulo 2^64 via std::stoull.
        wrapped = self.root / "wrapped.xyz"
        wrapped.write_text("-18446744073709551615\nwraparound\nH 0.0 0.0 0.0\n")
        wrapped_result = self.cli("resources", str(wrapped))
        self.assertNotEqual(wrapped_result.returncode, 0)
        self.assertEqual(wrapped_result.stdout, "")
        self.assertIn("positive atom count", wrapped_result.stderr)

        # Huge header count on a tiny 2-line file must hit EOF cleanly without OOM.
        huge = self.root / "huge.xyz"
        huge.write_text("4294967295\nmalformed huge count\n")
        huge_result = self.cli("resources", str(huge))
        self.assertNotEqual(huge_result.returncode, 0)
        self.assertEqual(huge_result.stdout, "")
        self.assertIn("XYZ ended before all atom records were read", huge_result.stderr)

        # Leading/trailing whitespace (including CRLF) around a valid count still parses.
        padded = self.root / "padded.xyz"
        padded.write_text("  2  \r\npadded header\r\nH 0 0 -0.37\r\nH 0 0 0.37\r\n")
        padded_result = self.cli("resources", str(padded))
        self.assertEqual(padded_result.returncode, 0, padded_result.stderr)


if __name__ == "__main__":
    unittest.main()
