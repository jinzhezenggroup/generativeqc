"""Validate that CLI generated rows reproduce the canonical MethodIR primitives."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from generate_cli_method_catalog import render, rows


class NativeMethodirProjectionTests(unittest.TestCase):
    def test_wb97x_d3_keeps_the_published_host_point_and_correction(self) -> None:
        from dataclasses import replace

        from generativeqc_compiler.method.host_range_point import find_point
        from generativeqc_compiler.method.ks_execution import compile_ks_execution_plan
        from generativeqc_compiler.method.spec import resolve_method
        from generativeqc_compiler.xc.host_range_point import DOMAIN

        table = {row.name: row for row in rows()}
        for spin, suffix in (("unpolarized", "rks"), ("polarized", "uks")):
            with self.subTest(spin=spin):
                method = resolve_method("WB97X-D3", spin=spin)
                plan = compile_ks_execution_plan(method)
                point = find_point(replace(plan, post_scf=()))
                self.assertIsNotNone(point)
                self.assertEqual(point.code, 0x4000E)
                row = table[f"wb97x-d3-{suffix}"]
                self.assertTrue(row.cpu)
                self.assertEqual(row.domain, DOMAIN)
                self.assertEqual(row.identity, method.identity)
                self.assertEqual(row.components, (("HYB_GGA_XC_WB97X_D3", 1.0),))
                self.assertNotEqual(row.dispersion[0], 0)

    def test_cam_d4_catalog_keeps_range_and_correction(self) -> None:
        table = {row.name: row for row in rows()}
        for suffix in ("rks", "uks"):
            bare = table[f"cam-b3lyp-{suffix}"]
            corrected = table[f"cam-b3lyp-d4(bj-eeq-atm)-{suffix}"]
            self.assertTrue(corrected.cpu)
            self.assertTrue(bare.cuda)
            self.assertEqual(corrected.cuda, bare.cuda)
            self.assertEqual(corrected.domain, bare.domain)
            self.assertEqual(corrected.components, bare.components)
            self.assertEqual(corrected.exchange, bare.exchange)
            self.assertNotEqual(corrected.identity, bare.identity)
            self.assertEqual(corrected.dispersion[0], 3)

    def test_every_admitted_graph_preserves_both_identities(self) -> None:
        from generativeqc_compiler.method.named_ks_graph import decode_named_ks_graph

        transported_tags = set()
        for row in rows():
            with self.subTest(selector=row.name):
                if not (row.cpu or row.cuda):
                    self.assertEqual((row.graph, row.manifest_identity), ("", ""))
                    continue
                graph = decode_named_ks_graph(
                    row.graph.encode("ascii"),
                    identifier=row.source,
                    spin="unpolarized" if row.spin == 1 else "polarized",
                )
                self.assertEqual(graph.identity, row.identity)
                self.assertEqual(graph.manifest_identity, row.manifest_identity)
                transported_tags.update(node.kind for node in graph.primitives)
        self.assertEqual(
            transported_tags,
            {
                "semilocal_xc",
                "exact_exchange",
                "range_separated_exchange",
                "nonlocal_correlation",
                "dispersion_correction",
                "geometric_counterpoise",
                "pt2_correlation",
            },
        )

    def test_b3lyp_bj_complete_native_program_uses_canonical_total_identity(
        self,
    ) -> None:
        from generativeqc_compiler.method.spec import resolve_method

        table = {row.name: row for row in rows()}
        for spin, suffix in (("unpolarized", "rks"), ("polarized", "uks")):
            total = resolve_method("B3LYP-D3(BJ)", spin=spin)
            row = table[f"b3lyp-d3(bj)-{suffix}"]
            bare = table[f"b3lyp-{suffix}"]
            self.assertTrue(row.cpu)
            self.assertEqual(row.identity, total.identity)
            self.assertEqual(row.components, bare.components)
            self.assertEqual(row.exchange, bare.exchange)
            correction = total.primitives[-1].specification
            self.assertEqual(
                row.dispersion[:6],
                (1, correction.s6, correction.s8, 0, correction.a1, correction.a2),
            )

    def test_wb97x_d_catalog_preserves_the_native_chg_graph(self) -> None:
        from generativeqc_compiler.method.dispersion import ChgSpec
        from generativeqc_compiler.method.named_ks_graph import decode_named_ks_graph
        from generativeqc_compiler.method.spec import resolve_method

        table = {row.name: row for row in rows()}
        for suffix, spin in (("rks", "unpolarized"), ("uks", "polarized")):
            with self.subTest(spin=spin):
                row = table[f"wb97x-d-{suffix}"]
                self.assertTrue(row.cpu)
                self.assertFalse(row.cuda)
                self.assertEqual(row.dispersion[0], 4)
                graph = decode_named_ks_graph(
                    row.graph.encode("ascii"), identifier=row.source, spin=spin
                )
                self.assertEqual(graph.primitives[-1].specification, ChgSpec())
                self.assertEqual(graph, resolve_method("WB97X-D", spin=spin))
                self.assertEqual(graph.identity, row.identity)
                self.assertEqual(graph.manifest_identity, row.manifest_identity)

    def test_generator_needs_no_installed_runtime_dependencies(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "catalog.hpp"
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-S",
                    str(ROOT / "tools" / "generate_cli_method_catalog.py"),
                    "--output",
                    str(output),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(output.read_text(encoding="utf-8"), render(rows()))

    def test_automatic_bulk_selectors_preserve_the_public_resolver(self) -> None:
        from generativeqc_compiler.method.bulk_ks import resolve_bulk_ks
        from generativeqc_compiler.xc.density_work import DENSITY_WORK_DOMAIN
        from generativeqc_compiler.xc.libxc_work import LIBXC_WORK_DOMAIN

        table = {row.name: row for row in rows()}
        for functional, domain in (
            ("LDA_C_CHACHIYO", DENSITY_WORK_DOMAIN),
            ("GGA_X_APBE", LIBXC_WORK_DOMAIN),
            ("MGGA_X_LTA", LIBXC_WORK_DOMAIN),
        ):
            for prefix, spin in (
                ("libxc:", "unpolarized"),
                ("libxc-uks:", "polarized"),
            ):
                with self.subTest(functional=functional, spin=spin):
                    row = table[prefix + functional.lower()]
                    resolved = resolve_bulk_ks(functional, spin=spin)
                    self.assertEqual(row.identity, resolved.method.identity)
                    self.assertEqual(row.components, ((functional, 1.0),))
                    self.assertEqual(row.domain, domain)
                    self.assertTrue(row.cpu)
                    self.assertTrue(row.cuda)
                    self.assertEqual(row.exchange, ())

    def test_semantic_projection_and_backend_gates(self) -> None:
        table = {row.name: row for row in rows()}
        self.assertGreater(len(table), 10)
        pbe0 = table["pbe0-rks"]
        self.assertEqual(pbe0.source, "PBE0")
        self.assertEqual(
            dict(pbe0.components),
            {"GGA_X_PBE": 0.75, "GGA_C_PBE": 1.0},
        )
        self.assertEqual(pbe0.exchange, ((1, 0.25, 0.0),))
        self.assertEqual(len(pbe0.identity), 64)
        self.assertTrue(pbe0.cpu)
        self.assertTrue(pbe0.cuda)
        self.assertEqual(table["pbe0-uks"].spin, 2)
        self.assertNotEqual(pbe0.identity, table["pbe0-uks"].identity)
        for name in ("pbe0", "rscan0", "r2scan0", "mn15"):
            for prefix, suffix in (("libxc:", "rks"), ("libxc-uks:", "uks")):
                imported = table[prefix + name]
                ordinary = table[f"{name}-{suffix}"]
                self.assertEqual(imported.identity, ordinary.identity)
                self.assertEqual(imported.domain, ordinary.domain)
                self.assertEqual(imported.components, ordinary.components)
                self.assertEqual(imported.exchange, ordinary.exchange)
                self.assertEqual(
                    (imported.cpu, imported.cuda), (ordinary.cpu, ordinary.cuda)
                )

        b3lyp = table["b3lyp-rks"]
        self.assertEqual(len(b3lyp.components), 4)
        self.assertEqual(b3lyp.exchange, ((1, 0.2, 0.0),))
        self.assertTrue(b3lyp.cpu)
        self.assertTrue(b3lyp.cuda)

        for name in ("m06-2x-rks", "mn15-uks"):
            with self.subTest(name=name):
                self.assertTrue(table[name].cpu)
                self.assertTrue(table[name].cuda)

        nonlocal_row = table["wb97m-v-rks"]
        self.assertTrue(nonlocal_row.cpu)
        self.assertTrue(nonlocal_row.cuda)
        self.assertEqual(nonlocal_row.range_omega, 0.3)
        self.assertEqual(nonlocal_row.exchange, ((2, 0.15, 0.3), (3, 1.0, 0.3)))
        self.assertEqual(nonlocal_row.nonlocal_correlation, (1, 6.0, 0.01, 1.0))
        for suffix in ("rks", "uks"):
            revised = table[f"r2scan+rvv10-{suffix}"]
            self.assertTrue(revised.cuda)
            self.assertTrue(revised.cpu)
            self.assertEqual(revised.exchange, ())
            self.assertEqual(revised.nonlocal_correlation, (2, 11.95, 0.0093, 1.0))
        for suffix in ("rks", "uks"):
            b2plyp = table[f"b2plyp-{suffix}"]
            self.assertTrue(b2plyp.cpu)
            self.assertFalse(b2plyp.cuda)
            self.assertEqual(b2plyp.pt2_correlation, (0.27, 0.27, False))
            dsd = table[f"dsdpbep86-d3(bj)-{suffix}"]
            self.assertTrue(dsd.cpu)
            self.assertFalse(dsd.cuda)
            self.assertEqual(dsd.pt2_correlation, (0.52, 0.22, False))
            self.assertEqual(dsd.dispersion[0], 1)
        for name in ("pbe-d3(bj)-rks", "pbe0-d3(0)-uks", "b3lyp-d4(bj-eeq-atm)-rks"):
            self.assertTrue(table[name].cpu)
            self.assertNotEqual(table[name].dispersion[0], 0)
        self.assertTrue(table["r2scan-3c-rks"].cuda)
        self.assertTrue(table["r2scan-3c-rks"].cpu)
        self.assertTrue(table["r2scan-3c-rks"].bound_basis)
        self.assertEqual("", table["r2scan-3c-rks"].reason)

    def test_slater_exchange_compositions_keep_their_own_correlation(self) -> None:
        from generativeqc_compiler.method.spec import resolve_method

        table = {row.name: row for row in rows()}
        for suffix, spin in (("rks", "unpolarized"), ("uks", "polarized")):
            for method, correlation, coefficient in (
                ("b3lyp3", "LDA_C_VWN_3", 0.19),
                ("b3lyp5", "LDA_C_VWN", 0.19),
                ("mb3lyp-rc04", "LDA_C_RC04", 0.5383),
            ):
                with self.subTest(method=method, spin=spin):
                    row = table[f"{method}-{suffix}"]
                    self.assertTrue(row.cpu)
                    self.assertEqual(
                        row.identity, resolve_method(method.upper(), spin=spin).identity
                    )
                    self.assertEqual(
                        dict(row.components),
                        {
                            "LDA_X": 0.08,
                            "GGA_X_B88": 0.72,
                            "GGA_C_LYP": 0.81,
                            correlation: coefficient,
                        },
                    )
                    self.assertEqual(row.exchange, ((1, 0.2, 0.0),))

    def test_signed_hybrids_keep_the_subtracted_component(self) -> None:
        table = {row.name: row for row in rows()}
        for suffix in ("rks", "uks"):
            for method, component, weight, exchange in (
                ("b3lyp-mcm1", "LDA_C_VWN_RPA", -0.1779, 0.1986),
                ("b3p86-nwchem", "LDA_C_PZ", -0.81, 0.20),
            ):
                with self.subTest(method=method, spin=suffix):
                    row = table[f"{method}-{suffix}"]
                    self.assertTrue(row.cpu)
                    self.assertEqual(dict(row.components)[component], weight)
                    self.assertEqual(row.exchange, ((1, exchange, 0.0),))

    def test_render_is_deterministic_and_complete(self) -> None:
        catalog = rows()
        self.assertEqual(
            tuple(sorted(item.name for item in catalog)),
            tuple(item.name for item in catalog),
        )
        generated = render(catalog)
        self.assertEqual(generated, render(catalog))
        self.assertIn('{"pbe0-rks", "PBE0"', generated)
        self.assertIn('{"b3lyp-uks", "B3LYP"', generated)
        self.assertTrue(all(row.cpu or row.cuda or row.reason for row in catalog))
        self.assertIn("constexpr const Method* find_method", generated)


if __name__ == "__main__":
    unittest.main()
