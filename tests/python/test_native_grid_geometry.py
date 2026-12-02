"""Build-only geometry AD and opt-in Slurm native moving-grid qualification.

The oracle differentiates polynomial Gaussians independently and evaluates
displaced long-double Becke *values*. No production derivative or runtime is
used to form expected nuclear derivatives.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
import pytest
from generativeqc_compiler.common.array_graph import evaluate_array_graph
from generativeqc_compiler.xc.grid_geometry_response import (
    ao_motion_program,
    ao_s_radial_moment_program,
    ao_s_radial_spatial_program,
    local_program,
    lower_cuda_geometry_powers,
)
from numpy.polynomial import Polynomial


def _indices(order: int) -> tuple[tuple[int, int, int], ...]:
    """Ordinary libcint/CCA derivative layout, independently enumerated."""
    return (
        (0, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (2, 0, 0),
        (1, 1, 0),
        (1, 0, 1),
        (0, 2, 0),
        (0, 1, 1),
        (0, 0, 2),
        (3, 0, 0),
        (2, 1, 0),
        (2, 0, 1),
        (1, 2, 0),
        (1, 1, 1),
        (1, 0, 2),
        (0, 3, 0),
        (0, 2, 1),
        (0, 1, 2),
        (0, 0, 3),
    )[: (1, 4, 10, 20)[order]]


def _fixture(atoms: int = 3, iterations: int = 3, points_per_atom: int = 3) -> dict:
    """Normalized-ABI s/p/real-spherical d/f polynomial records, two primitives."""
    random = np.random.default_rng(1949 + atoms)
    centers = random.normal(size=(atoms, 3)) * 1.7
    terms = [
        [(1.0, (0, 0, 0))],
        [(0.8, (0, 1, 0))],
        [(-0.3, (2, 0, 0)), (-0.3, (0, 2, 0)), (0.6, (0, 0, 2))],
        [(0.4, (0, 0, 3)), (-0.6, (2, 0, 1)), (-0.6, (0, 2, 1))],
    ]
    primitives = np.array([[0.7, 0.8], [1.1, -0.2]] * len(terms))
    records = np.zeros((len(terms), 16))
    for orbital, polynomial in enumerate(terms):
        records[orbital, :4] = (orbital % atoms, 2 * orbital, 2, len(polynomial))
        for term, (coefficient, powers) in enumerate(polynomial):
            records[orbital, 4 + 4 * term : 8 + 4 * term] = (*powers, coefficient)
    owner = np.repeat(np.arange(atoms), points_per_atom)
    points = centers[owner] + random.normal(scale=0.6, size=(len(owner), 3))
    fixture = {
        "centers": centers,
        "primitives": primitives,
        "records": records,
        "points": points,
        "owner": owner,
        "iterations": iterations,
        "atomic": random.uniform(0.2, 0.7, len(owner)),
        "left": random.normal(scale=0.2, size=(atoms, 3)),
        "right": random.normal(scale=0.2, size=(atoms, 3)),
    }
    fixture["weights"] = _partition(fixture)
    return fixture


def _partition(fixture: dict, left: float = 0, right: float = 0) -> np.ndarray:
    """Independent unscreened long-double direct products at displaced geometry.

    Extended precision keeps the oracle distinct from the native shared-scaled
    four-jet product. Only values are computed here; derivatives use differences.
    """
    dtype = np.longdouble
    centers = (
        fixture["centers"].astype(dtype)
        + dtype(left) * fixture["left"].astype(dtype)
        + dtype(right) * fixture["right"].astype(dtype)
    )
    owner = fixture["owner"]
    points = (
        fixture["points"].astype(dtype)
        + dtype(left) * fixture["left"][owner].astype(dtype)
        + dtype(right) * fixture["right"][owner].astype(dtype)
    )
    distances = np.sqrt(np.sum((points[:, None] - centers) ** 2, axis=2))
    products = np.ones_like(distances)
    for first in range(len(centers)):
        for second in range(first):
            separation = np.sqrt(np.sum((centers[first] - centers[second]) ** 2))
            coordinate = np.clip(
                (distances[:, first] - distances[:, second]) / separation, -1, 1
            )
            if "radii" in fixture:
                radii = fixture["radii"].astype(dtype)
                ratio = np.sqrt(radii[second] / radii[first])
                adjustment = np.clip((ratio - 1 / ratio) / 4, -0.5, 0.5)
                coordinate = coordinate + adjustment * (1 - coordinate * coordinate)
            for _ in range(fixture["iterations"]):
                coordinate = coordinate * (3 - coordinate * coordinate) / 2
            pair = np.clip((1 - coordinate) / 2, 0, 1)
            products[:, first] *= pair
            products[:, second] *= 1 - pair
    return (
        fixture["atomic"].astype(dtype)
        * products[np.arange(len(owner)), owner]
        / products.sum(axis=1)
    )


def _gaussians(fixture: dict, indices: tuple) -> np.ndarray:
    """Differentiate explicit polynomial times exp(-a*r^2), not compiler jets."""
    points, records = fixture["points"], fixture["records"]
    jets = np.zeros((len(indices), len(points), len(records)))
    for orbital, record in enumerate(records):
        atom, begin, count, terms = record[:4].astype(int)
        displacement = points - fixture["centers"][atom]
        for jet, derivative in enumerate(indices):
            for exponent, weight in fixture["primitives"][begin : begin + count]:
                for term in range(terms):
                    powers = record[4 + 4 * term : 7 + 4 * term].astype(int)
                    value = np.full(len(points), record[7 + 4 * term] * weight)
                    for axis in range(3):
                        factor = Polynomial([0] * powers[axis] + [1])
                        for _ in range(derivative[axis]):
                            factor = (
                                factor.deriv() - Polynomial([0, 2 * exponent]) * factor
                            )
                        value *= factor(displacement[:, axis])
                    jets[jet, :, orbital] += value * np.exp(
                        -exponent * np.sum(displacement**2, axis=1)
                    )
    return jets


def _ao_motion(fixture: dict, jets: np.ndarray) -> np.ndarray:
    """Independent first/mixed spatial tensor contraction, including xy twice."""
    lookup: dict[tuple[int, ...], int] = {
        powers: offset for offset, powers in enumerate(_indices(3))
    }
    ao_atoms = fixture["records"][:, 0].astype(int)
    motion = [
        fixture[name][fixture["owner"], None] - fixture[name][ao_atoms][None]
        for name in ("left", "right")
    ]
    result = np.zeros((3, 4, len(fixture["points"]), len(ao_atoms)))
    for base_index, base in enumerate(_indices(1)):
        for axis in range(3):
            shifted = tuple(
                degree + int(index == axis) for index, degree in enumerate(base)
            )
            for direction in range(2):
                result[direction, base_index] += (
                    motion[direction][:, :, axis] * jets[lookup[shifted]]
                )
            for other in range(3):
                second = tuple(
                    degree + int(index == other) for index, degree in enumerate(shifted)
                )
                result[2, base_index] += (
                    motion[0][:, :, axis]
                    * motion[1][:, :, other]
                    * jets[lookup[second]]
                )
    return result


def test_build_time_ao_motion_has_independent_polynomial_oracle() -> None:
    fixture = _fixture()
    jets = _gaussians(fixture, _indices(3))
    graph, roots = ao_motion_program()
    ao_atoms = fixture["records"][:, 0].astype(int)
    feeds = {f"x{axis}": 0.0 for axis in range(3)}
    feeds.update({f"jet{index}": jet for index, jet in enumerate(jets)})
    for name in ("left", "right"):
        motion = fixture[name][fixture["owner"], None] - fixture[name][ao_atoms][None]
        feeds.update({f"{name}{axis}": motion[:, :, axis] for axis in range(3)})
    actual = (
        np.array(evaluate_array_graph(graph, roots, feeds))
        .reshape(4, 3, len(fixture["points"]), len(ao_atoms))
        .transpose(1, 0, 2, 3)
    )
    np.testing.assert_allclose(
        actual, _ao_motion(fixture, jets), atol=3e-15, rtol=3e-14
    )


def _radial_fixture(points_per_atom: int = 5) -> dict:
    """Signed s contractions with shared centers."""
    fixture = _fixture(points_per_atom=points_per_atom)
    records = fixture["records"]
    records[:, 3:] = 0
    records[:, 3] = 1
    records[:, 7] = [1.0, -0.8, 0.6, 0.4]
    # A grid point must not coincide with a center for Becke motion. The
    # algebra-only test below separately covers the AO jet at coincidence.
    return fixture


def test_radial_spatial_pullback_matches_independent_gaussians() -> None:
    fixture = _radial_fixture()
    fixture["points"][0] = fixture["centers"][0]
    moment_graph, moment_roots = ao_s_radial_moment_program()
    spatial_graph, spatial_roots = ao_s_radial_spatial_program()
    columns = []
    for record in fixture["records"]:
        center, begin, count = record[:3].astype(int)
        distance = fixture["points"] - fixture["centers"][center]
        variables = {f"d{axis}": distance[:, axis] for axis in range(3)}
        terms = [
            evaluate_array_graph(
                moment_graph,
                moment_roots,
                dict(variables, exponent=exponent, weight=record[7] * weight),
            )
            for exponent, weight in fixture["primitives"][begin : begin + count]
        ]
        moments = np.sum(terms, axis=0)
        columns.append(
            evaluate_array_graph(
                spatial_graph,
                spatial_roots,
                {
                    **variables,
                    **{f"moment{index}": value for index, value in enumerate(moments)},
                },
            )
        )
    np.testing.assert_allclose(
        np.stack(columns, axis=-1),
        _gaussians(fixture, _indices(3)),
        atol=3e-15,
        rtol=5e-14,
    )


@pytest.mark.parametrize("kind,limit", [("norm", 250), ("ratio", 300)])
def test_cuda_geometry_power_lowering_retains_extended_range(
    kind: str, limit: int
) -> None:
    graph, original, names = local_program(kind)
    lowered = lower_cuda_geometry_powers(kind, graph, original, names)
    for exponent in (-limit - 10, -limit, -limit + 1, 0, limit - 1, limit, limit + 10):
        scale = 2.0**exponent
        if kind == "norm":
            variables = {"x": scale, "y": 0.0, "z": 0.0}
            variables.update(lx=0.0, ly=0.5 * scale, lz=0.0)
            variables.update(rx=0.0, ry=0.25 * scale, rz=0.0)
            variables.update(lrx=0.0, lry=0.0, lrz=0.0)
        else:
            variables = {
                "a": 0.3 * scale,
                "b": scale,
                "la": 0.2 * scale,
                "lb": 0.7 * scale,
            }
            variables.update(ra=0.4 * scale, rb=0.6 * scale, lra=0.0, lrb=0.0)
        expected = [graph.evaluate(root, variables) for root in original]
        assert np.isfinite(expected).all()
        np.testing.assert_allclose(
            [graph.evaluate(root, variables) for root in lowered],
            expected,
            rtol=4e-15,
            atol=0,
        )


def test_geometry_aot_generator_is_deterministic_and_build_only(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    script = """
import runpy, sys
class Deny:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'generativeqc', 'cupy', 'torch', 'pyscf'}:
            raise RuntimeError('forbidden build-time runtime import: ' + fullname)
sys.meta_path.insert(0, Deny())
sys.argv = ['generate_grid_geometry_response.py', '--output', sys.argv[1]]
runpy.run_path('tools/generate_grid_geometry_response.py', run_name='__main__')
"""
    outputs = [tmp_path / name for name in ("first.cuh", "second.cuh")]
    for output in outputs:
        subprocess.run(
            [sys.executable, "-c", script, str(output)],
            cwd=root,
            check=True,
            capture_output=True,
            timeout=30,
        )
    assert outputs[0].read_bytes() == outputs[1].read_bytes()


def test_native_host_geometry_admission_without_cuda_initialization() -> None:
    """Pure checked planning is usable with no device or runtime compiler."""
    executable = os.environ.get("GENERATIVEQC_CUDA_GRID_GEOMETRY_PROBE")
    if not executable:
        pytest.skip("set GENERATIVEQC_CUDA_GRID_GEOMETRY_PROBE for host admission")
    process = subprocess.run(
        [str(Path(executable).resolve()), "--host-check"],
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
        env=dict(
            os.environ,
            PATH="/nonexistent",
            PYTHONHOME="/nonexistent",
            PYTHONPATH="/nonexistent",
        ),
    )
    assert process.returncode == 0, process.stderr
    assert json.loads(process.stdout)["host_admission_without_cuda_initialization"]


def _native(
    fixture: dict,
    tmp_path: Path,
    *,
    reject: bool = False,
    point_tile: int | None = None,
    topology: str | None = None,
    replay: str | None = None,
) -> tuple:
    executable = os.environ.get("GENERATIVEQC_CUDA_GRID_GEOMETRY_PROBE")
    if not executable:
        pytest.skip("set GENERATIVEQC_CUDA_GRID_GEOMETRY_PROBE inside finite Slurm job")
    path = Path(executable).resolve()
    assert path.is_file()
    source, output = tmp_path / "input.bin", tmp_path / "output.bin"
    atoms, primitives, nao = (
        len(fixture[name]) for name in ("centers", "primitives", "records")
    )
    with source.open("wb") as stream:
        np.array(
            [
                atoms,
                primitives,
                nao,
                len(fixture["points"]),
                fixture["iterations"],
                0 if "radii" in fixture else len(fixture["points"]) // atoms,
            ],
            dtype=np.uint64,
        ).tofile(stream)
        np.array([1e-12], dtype=np.float64).tofile(stream)
        for name in (
            "centers",
            "primitives",
            "records",
            "points",
            "weights",
            "atomic",
            *(("offsets", "radii") if "radii" in fixture else ()),
            "left",
            "right",
        ):
            np.asarray(fixture[name], dtype=np.float64).tofile(stream)
        if topology == "mixed-right-batch":
            _gaussians(fixture, _indices(3)).tofile(stream)
    process = subprocess.run(
        [
            str(path),
            str(source),
            str(output),
            *(
                [topology]
                if topology is not None
                else [replay]
                if replay is not None
                else ["reject"]
                if reject
                else [str(point_tile)]
                if point_tile is not None
                else []
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
        env=dict(
            os.environ,
            PATH="/nonexistent",
            PYTHONHOME="/nonexistent",
            PYTHONPATH="/nonexistent",
        ),
    )
    assert process.returncode == 0, process.stderr
    receipt = json.loads(process.stdout)
    if topology == "mixed-right-batch":
        return (), receipt
    if reject or topology in ("understated", "radial-reject"):
        assert receipt["prepare_rejected"]
        return (), receipt
    values = np.fromfile(output, dtype=np.float64)
    panel = len(fixture["points"]) * nao
    points = len(fixture["points"])
    compact = topology is not None and topology.startswith("radial")
    spatial_values = 0 if compact else 20 * panel
    moving_end = spatial_values + 12 * panel
    assert len(values) == moving_end + 9 * points
    owners = fixture["owner"]
    np.testing.assert_array_equal(
        values[moving_end + 3 * points :].reshape(2, points, 3),
        np.stack((fixture["left"][owners], fixture["right"][owners])),
    )
    return (
        None if compact else values[:spatial_values].reshape(20, -1, nao),
        values[spatial_values:moving_end].reshape(3, 4, -1, nao),
        values[moving_end : moving_end + 3 * points].reshape(3, -1),
    ), receipt


def _weight_differences(fixture: dict, step: float) -> np.ndarray:
    return np.array(
        [
            (_partition(fixture, step) - _partition(fixture, -step)) / (2 * step),
            (_partition(fixture, 0, step) - _partition(fixture, 0, -step)) / (2 * step),
            (
                _partition(fixture, step, step)
                - _partition(fixture, step, -step)
                - _partition(fixture, -step, step)
                + _partition(fixture, -step, -step)
            )
            / (4 * step**2),
        ],
        dtype=np.float64,
    )


def _wide_weight_differences(fixture: dict, step: float) -> np.ndarray:
    """60-digit displaced values avoid far-radial mixed-difference cancellation.

    In molecular radial tails a switching rounding unit can become 1e-10 in
    weighted units and then be amplified by 1/h^2. Form the entire difference
    before converting back to FP64; the derivative under test remains native.
    """
    with localcontext() as context:
        context.prec = 60
        centers, points, left, right = (
            [
                [Decimal.from_float(float(value)) for value in row]
                for row in fixture[name]
            ]
            for name in ("centers", "points", "left", "right")
        )
        atomic = [Decimal.from_float(float(value)) for value in fixture["atomic"]]
        step_wide = Decimal.from_float(step)
        zero = Decimal(0)

        def distance(first: list, second: list) -> Decimal:
            return sum(
                (first_component - second_component) ** 2
                for first_component, second_component in zip(first, second, strict=True)
            ).sqrt()

        def value(left_step: Decimal, right_step: Decimal) -> list:
            moved_centers = [
                [
                    value + left_step * dl + right_step * dr
                    for value, dl, dr in zip(center, dl_row, dr_row, strict=True)
                ]
                for center, dl_row, dr_row in zip(centers, left, right, strict=True)
            ]
            separations = {
                (first, second): distance(moved_centers[first], moved_centers[second])
                for first in range(len(centers))
                for second in range(first)
            }
            result = []
            for index, point in enumerate(points):
                owner = fixture["owner"][index]
                moved_point = [
                    coordinate + left_step * dl + right_step * dr
                    for coordinate, dl, dr in zip(
                        point, left[owner], right[owner], strict=True
                    )
                ]
                distances = [distance(moved_point, center) for center in moved_centers]
                products = [Decimal(1) for _ in centers]
                for first in range(len(centers)):
                    for second in range(first):
                        coordinate = min(
                            Decimal(1),
                            max(
                                Decimal(-1),
                                (distances[first] - distances[second])
                                / separations[first, second],
                            ),
                        )
                        for _ in range(fixture["iterations"]):
                            coordinate = coordinate * (3 - coordinate * coordinate) / 2
                        pair = min(Decimal(1), max(zero, (1 - coordinate) / 2))
                        products[first] *= pair
                        products[second] *= 1 - pair
                result.append(atomic[index] * products[owner] / sum(products))
            return result

        displaced = {
            (dl, dr): value(dl * step_wide, dr * step_wide)
            for dl, dr in (
                (1, 0),
                (-1, 0),
                (0, 1),
                (0, -1),
                (1, 1),
                (1, -1),
                (-1, 1),
                (-1, -1),
            )
        }
        return np.array(
            [
                [
                    (positive - negative) / (2 * step_wide)
                    for positive, negative in zip(
                        displaced[1, 0], displaced[-1, 0], strict=True
                    )
                ],
                [
                    (positive - negative) / (2 * step_wide)
                    for positive, negative in zip(
                        displaced[0, 1], displaced[0, -1], strict=True
                    )
                ],
                [
                    (pp - pm - mp + mm) / (4 * step_wide**2)
                    for pp, pm, mp, mm in zip(
                        displaced[1, 1],
                        displaced[1, -1],
                        displaced[-1, 1],
                        displaced[-1, -1],
                        strict=True,
                    )
                ],
            ],
            dtype=np.float64,
        )


def test_independent_displaced_value_oracles_agree() -> None:
    fixture = _fixture()
    for step in (0.004, 0.002):
        np.testing.assert_allclose(
            _wide_weight_differences(fixture, step),
            _weight_differences(fixture, step),
            atol=3e-12,
            rtol=1e-9,
        )


def test_native_topology_work_bound_is_checked_on_device(tmp_path: Path) -> None:
    """Tighter admission must count contracted AO incidences, not all primitives."""
    fixture = _fixture()
    baseline, original = _native(fixture, tmp_path)
    bounded, receipt = _native(fixture, tmp_path, topology="topology")
    for actual, expected in zip(bounded, baseline, strict=True):
        np.testing.assert_array_equal(actual, expected)
    assert receipt["ao_primitive_term_bound"] < original["ao_primitive_term_bound"]
    np.testing.assert_allclose(
        bounded[0], _gaussians(fixture, _indices(3)), atol=2e-13, rtol=2e-12
    )
    _native(fixture, tmp_path, topology="understated")


@pytest.mark.parametrize(
    ("nao", "points_per_atom", "coincident"),
    ((3, 41, False), (3, 41, True), (9, 1367, True), (32, 41, True), (96, 1367, True)),
    ids=("affine", "affine-coincident", "fused", "tiled", "tiled-two-point-tiles"),
)
def test_native_grid_mixed_right_batch(
    tmp_path: Path, nao: int, points_per_atom: int, coincident: bool
) -> None:
    fixture = _fixture(points_per_atom=points_per_atom)
    records = fixture["records"][np.arange(nao) % 3]
    # Distinguish replicated AOs so crossing an AO tile cannot mask a bad index.
    records[:, (7, 11, 15)] *= 1 + np.arange(nao)[:, None] / (2 * nao)
    fixture["records"] = records
    fixture["primitives"] = fixture["primitives"][:6]
    if coincident:
        fixture["points"][fixture["owner"] == 1] += (
            fixture["centers"][0] - fixture["centers"][1]
        )
        fixture["centers"][1] = fixture["centers"][0]
    # The probe supplies finite measure jets separately. The Becke geometry
    # owner has its own refusal test at exact nuclear coincidence.
    fixture["weights"] = fixture["atomic"] / len(fixture["points"])
    _, receipt = _native(fixture, tmp_path, topology="mixed-right-batch")
    assert receipt["mixed_right_batch"] and receipt["one_short_fallback"]


@pytest.mark.parametrize("mode", ("radial", "radial-replay", "radial-cartesian"))
def test_native_radial_s_admission_and_actions(tmp_path: Path, mode: str) -> None:
    fixture = _radial_fixture(1366 if mode == "radial-cartesian" else 5)
    if mode == "radial-cartesian":
        # Exercise the fused XC adjoint's all-left scratch, not a tiny shape
        # whose fallback only admits a single Cartesian row.
        fixture["records"] = np.tile(fixture["records"], (2, 1))
        fixture["left"] = np.eye(9)[4].reshape(3, 3)
        fixture["right"] = np.eye(9)[1].reshape(3, 3)
    (_, _, weights), expanded = _native(fixture, tmp_path, topology="topology")
    (spatial, motion, compact_weights), compact = _native(
        fixture, tmp_path, topology=mode
    )
    assert spatial is None
    assert compact["workspace_bytes"] < expanded["workspace_bytes"]
    if mode == "radial":
        assert (
            5 * compact["ao_primitive_term_bound"]
            == expanded["ao_primitive_term_bound"]
        )
    if mode == "radial-replay":
        assert compact["ao_replay_term_bound"] > 0
    jets = _gaussians(fixture, _indices(3))
    np.testing.assert_allclose(
        motion, _ao_motion(fixture, jets), rtol=2e-12, atol=2e-13
    )
    np.testing.assert_allclose(compact_weights, weights, rtol=2e-12, atol=2e-13)


def test_native_radial_s_refuses_nonconstant_packed_monomials(tmp_path: Path) -> None:
    fixture = _fixture()
    _native(fixture, tmp_path, topology="radial-reject")


def test_native_point_parallel_tiles_preserve_geometry(tmp_path: Path) -> None:
    """A non-divisible, multi-tile grid preserves jets and independent values."""
    fixture = _fixture(points_per_atom=345)
    baseline, _ = _native(fixture, tmp_path, point_tile=64)
    parallel, _ = _native(fixture, tmp_path, point_tile=1024)
    replay, receipt = _native(fixture, tmp_path, replay="replay")
    assert receipt["ao_primitive_term_bound"] == 0
    assert receipt["ao_replay_term_bound"] > 0
    for actual, expected in zip(replay, baseline, strict=True):
        np.testing.assert_array_equal(actual, expected)
    partial, cached = _native(fixture, tmp_path, replay="partial")
    assert cached["ao_primitive_term_bound"] > 0
    assert 0 < cached["ao_replay_term_bound"] < receipt["ao_replay_term_bound"]
    for actual, expected in zip(partial, baseline, strict=True):
        np.testing.assert_array_equal(actual, expected)
    for actual, expected in zip(parallel, baseline, strict=True):
        np.testing.assert_array_equal(actual, expected)
    expected = _gaussians(fixture, _indices(3))
    np.testing.assert_allclose(parallel[0], expected, atol=2e-13, rtol=2e-12)
    np.testing.assert_allclose(
        parallel[1], _ao_motion(fixture, expected), atol=2e-13, rtol=2e-12
    )
    coarse, fine = (_weight_differences(fixture, step) for step in (0.004, 0.002))
    np.testing.assert_allclose(
        parallel[2], (4 * fine - coarse) / 3, atol=2e-8, rtol=2e-6
    )


def test_native_borrowed_center_pairs_preserve_mixed_geometry(tmp_path: Path) -> None:
    """Force-style distance/slope storage gives the same independently checked jets."""
    fixture = _fixture(points_per_atom=9)
    baseline, _ = _native(fixture, tmp_path)
    prepared, receipt = _native(fixture, tmp_path, topology="prepared-centers")
    for actual, expected in zip(prepared, baseline, strict=True):
        np.testing.assert_allclose(actual, expected, atol=2e-14, rtol=2e-13)
    coarse, fine = (_weight_differences(fixture, step) for step in (0.004, 0.002))
    np.testing.assert_allclose(
        prepared[2], (4 * fine - coarse) / 3, atol=2e-8, rtol=2e-6
    )
    assert receipt["capacity_alias_finite_capture_revocation_gates"]


@pytest.mark.parametrize(
    "case",
    (
        "legacy",
        "adjusted",
        "extended_measure",
        "8_atoms_large_grid",
        "24_atoms",
        "25_atoms",
        "31_atoms",
        "32_atoms",
        "33_atoms",
        "33_atoms_radial",
        "36_atoms",
        "36_atoms_adjusted",
        "37_atoms",
        "37_atoms_fold",
        "65_atoms",
        "96_atoms",
        *(
            ("97_atoms", "97_atoms_fold")
            if os.environ.get("GENERATIVEQC_LARGE_CAPACITY_TESTS") == "1"
            else ()
        ),
    ),
)
def test_native_batched_cartesian_partition(tmp_path: Path, case: str) -> None:
    """Compare the actual cached row with displaced long-double quadratures."""
    atoms = int(case.split("_", 1)[0]) if "_atoms" in case else 3
    large_grid = case == "8_atoms_large_grid"
    wide = atoms > 32 or large_grid
    points_per_atom = {"8_atoms_large_grid": 8201, "33_atoms_radial": 125}.get(
        case, 1 if wide else 5
    )
    fixture = _fixture(atoms=atoms, points_per_atom=points_per_atom)
    if atoms > 3:
        # The matrix scratch must fit the rows for every nuclear coordinate,
        # as it would for a large molecule with at least one AO per atom.
        orbitals = np.arange(atoms) % len(fixture["records"])
        fixture["records"] = fixture["records"][orbitals]
        fixture["records"][:, :2] = np.column_stack(
            (np.arange(atoms), 2 * np.arange(atoms))
        )
        fixture["primitives"] = fixture["primitives"][
            (2 * orbitals[:, None] + np.arange(2)).ravel()
        ]
    fixture["left"] = np.eye(3 * atoms)[3 * atoms - 4].reshape(atoms, 3)
    fixture["right"] = np.eye(3 * atoms)[1].reshape(atoms, 3)
    if case in ("adjusted", "36_atoms_adjusted"):
        fixture["radii"] = np.resize([0.66, 1.14, 2.55], atoms)
        fixture["offsets"] = np.arange(atoms + 1) * points_per_atom
        fixture["atomic"][::3] *= -1
    if case in ("extended_measure", "24_atoms", "32_atoms"):
        # Force a scaled fallback among otherwise cacheable weights, including
        # in the larger fixture whose lane-local scratch uses a half warp.
        fixture["atomic"][0] *= 2.0**36
    topology = "cartesian"
    if wide:
        topology = "tiled-cartesian"
        if large_grid:
            topology += "-large-grid"
            # Force a scaled repair beyond the first tile at a point with a
            # nontrivial partition. Compare the full rows across both tiles.
            tail = slice(65_535, None)
            partition = fixture["weights"][tail] / fixture["atomic"][tail]
            repair_point = tail.start + np.argmin(abs(partition - 0.5))
            repair_atom = fixture["owner"][repair_point]
            fixture["atomic"][repair_point] *= 2.0**36
            fixture["left"] = np.eye(3 * atoms)[3 * repair_atom].reshape(atoms, 3)
            fixture["right"] = np.eye(3 * atoms)[3 * repair_atom + 1].reshape(atoms, 3)
        if case.endswith("_fold"):
            topology += "-fold"
            fixture["atomic"][::3] *= -1
            # A slight separation makes the quotient regular without removing
            # rounded-zero switches or resorting to the scaled fallback.
            separation = np.arange(atoms, dtype=float) * 0.7
            fixture["centers"][:, 0] += separation
            fixture["points"][:, 0] += separation[fixture["owner"]]
        if case == "33_atoms_radial":
            # Give the fused XC adjoint a realistic point count and a sparse
            # axis of well-separated centers, keeping repairs exceptional.
            separation = np.arange(atoms, dtype=float) * 4
            fixture["centers"][:, 0] += separation
            fixture["points"][:, 0] += separation[fixture["owner"]]
            fixture["records"][:, 3] = 1
            fixture["records"][:, 4:] = 0
            fixture["records"][:, 7] = 1
            topology = "radial-tiled-cartesian"
        if atoms == 65:
            # Choose a point with a nontrivial partition to exercise a nonzero
            # mixed repair and a second one to exhaust the one-point queue.
            repair = np.argsort(abs(fixture["weights"] / fixture["atomic"] - 0.5))[:2]
            fixture["atomic"][repair] *= 2.0**36
            repair_atom = fixture["owner"][repair[0]]
            fixture["left"] = np.eye(3 * atoms)[3 * repair_atom].reshape(atoms, 3)
            fixture["right"] = np.eye(3 * atoms)[3 * repair_atom + 1].reshape(atoms, 3)
            topology += "-repair"
        if case in ("96_atoms", "97_atoms"):
            topology += "-extended"
    fixture["weights"] = _partition(fixture)
    (_, _, weights), work = _native(fixture, tmp_path, topology=topology)
    if wide:
        assert work["tiled_cartesian_sweeps"] > 0
        assert (
            0
            < work["tiled_cartesian_repair_pair_bound"]
            < work["action_partition_pairs"]
        )
    coarse, fine = (_weight_differences(fixture, step) for step in (0.004, 0.002))
    scale = abs(fixture["atomic"])
    np.testing.assert_allclose(
        weights / scale, (4 * fine - coarse) / (3 * scale), atol=2e-8, rtol=2e-6
    )
    if atoms == 65:
        assert abs(weights[2, repair[0]] / scale[repair[0]]) > 1e-5
    if large_grid:
        assert abs(weights[2, repair_point] / scale[repair_point]) > 1e-5


@pytest.mark.parametrize("sliced", (False, True))
def test_native_wide_hydrogen_cartesian_quadrature(
    tmp_path: Path, sliced: bool
) -> None:
    """Check both directions of the terminal dimer against scalar geometry and XC."""
    atoms = 66 if sliced else 34
    radial_count, polar_count, azimuth_count = (3, 4, 6) if sliced else (12, 6, 12)
    centers = np.array(
        [
            (5.8 * (dimer % 4), 5.4 * (dimer // 4), 0.08 * dimer)
            for dimer in range(atoms // 2)
        ]
    )
    bonds = np.array(
        [
            (0.14 * (dimer % 3) - 0.14, 0.10 * (dimer % 2), 0.71)
            for dimer in range(atoms // 2)
        ]
    )
    centers = (
        centers[:, None, :] + bonds[:, None, :] * np.array([-1, 1])[None, :, None]
    ).reshape(-1, 3)
    radial, radial_weight = np.polynomial.legendre.leggauss(radial_count)
    radial = (1 + radial) / 2
    radius = radial / (1 - radial)
    polar, polar_weight = np.polynomial.legendre.leggauss(polar_count)
    azimuth = np.arange(azimuth_count) * (2 * np.pi / azimuth_count)
    zz, pp = np.meshgrid(polar, azimuth, indexing="ij")
    ring = np.sqrt(1 - zz**2)
    spheres = np.stack((ring * np.cos(pp), ring * np.sin(pp), zz), axis=-1).reshape(
        -1, 3
    )
    local_grid = (radius[:, None, None] * spheres).reshape(-1, 3)
    local_measure = (
        radial_weight[:, None]
        / 2
        * radial[:, None] ** 2
        / (1 - radial[:, None]) ** 4
        * np.repeat(polar_weight, azimuth_count)
        * (2 * np.pi / azimuth_count)
    ).ravel()
    points_per_atom = len(local_grid)
    records = np.zeros((atoms, 16))
    records[:, 0] = np.arange(atoms)
    records[:, 1] = np.arange(atoms)
    records[:, 2:4] = 1
    records[:, 7] = 1
    fixture = {
        "centers": centers,
        "records": records,
        "primitives": np.tile([0.5, 1.0], (atoms, 1)),
        "owner": np.repeat(np.arange(atoms), points_per_atom),
        "iterations": 3,
        "points": (centers[:, None, :] + local_grid).reshape(-1, 3),
        "atomic": np.tile(local_measure, atoms),
        "left": np.eye(3 * atoms)[3 * atoms - 4].reshape(atoms, 3),
        "right": np.eye(3 * atoms)[3 * atoms - 1].reshape(atoms, 3),
    }
    fixture["weights"] = _partition(fixture)
    topology = (
        "tiled-cartesian-quadrature-sliced" if sliced else "tiled-cartesian-quadrature"
    )
    _, receipt = _native(fixture, tmp_path, topology=topology)
    assert receipt["tiled_cartesian_sweeps"] > 0


@pytest.mark.parametrize("iterations", [1, 2, 3, 4, 5])
def test_native_mixed_geometry_and_source_lifetime(
    tmp_path: Path, iterations: int
) -> None:
    fixture = _fixture(iterations=iterations)
    (spatial, motion, weights), receipt = _native(fixture, tmp_path)
    expected = _gaussians(fixture, _indices(3))
    np.testing.assert_allclose(spatial, expected, atol=2e-13, rtol=2e-12)
    np.testing.assert_allclose(
        motion, _ao_motion(fixture, expected), atol=2e-13, rtol=2e-12
    )
    differences = [_weight_differences(fixture, step) for step in (0.004, 0.002)]
    errors = [np.max(abs(weights - value)) for value in differences]
    assert errors[1] < 0.28 * errors[0]
    np.testing.assert_allclose(
        weights, (4 * differences[1] - differences[0]) / 3, atol=2e-9, rtol=2e-7
    )
    assert receipt["capacity_alias_finite_capture_revocation_gates"]
    assert receipt["prepared_ao_values"] == spatial.size
    assert (
        receipt["ao_primitive_term_bound"]
        == spatial.size * len(fixture["primitives"]) * 3
    )
    assert receipt["action_ao_values"] == motion.size
    pairs = len(fixture["points"]) * 3
    assert (
        receipt["prepared_partition_pairs"]
        == receipt["action_partition_pairs"]
        == pairs
    )


@pytest.mark.parametrize(
    "case",
    [
        "translation",
        "one_atom",
        "same_direction",
        "swap",
        "many_atoms",
        "rounded_zero",
        "scaled_measure",
        "zero_measure",
    ],
)
def test_native_geometry_symmetries_and_extended_domain(
    tmp_path: Path, case: str
) -> None:
    fixture = _fixture(
        atoms=1 if case == "one_atom" else 40 if case == "many_atoms" else 3
    )
    if case == "translation":
        fixture["left"][:] = (0.2, -0.1, 0.3)
        fixture["right"][:] = (-0.1, 0.3, 0.2)
    elif case == "one_atom":
        fixture["points"][0] = fixture["centers"][0]
    elif case == "same_direction":
        fixture["right"] = fixture["left"].copy()
    elif case == "rounded_zero":
        fixture["points"][0] = fixture["centers"][0] + np.array([1e-8, -1e-8, 1e-8])
        fixture["weights"] = _partition(fixture)
    elif case == "scaled_measure":
        fixture["atomic"] *= np.geomspace(1e-8, 1e6, len(fixture["atomic"]))
        fixture["weights"] = _partition(fixture)
    elif case == "zero_measure":
        fixture["atomic"][0] = 0
        fixture["weights"] = _partition(fixture)
    (spatial, motion, weights), receipt = _native(fixture, tmp_path)
    if case in ("translation", "one_atom"):
        np.testing.assert_array_equal(motion, 0)
        np.testing.assert_array_equal(weights, 0)
    else:
        np.testing.assert_allclose(
            motion,
            _ao_motion(fixture, _gaussians(fixture, _indices(3))),
            atol=3e-13,
            rtol=3e-12,
        )
        steps = [_weight_differences(fixture, step) for step in (0.002, 0.001)]
        np.testing.assert_allclose(
            weights, (4 * steps[1] - steps[0]) / 3, atol=2e-8, rtol=2e-6
        )
    if case in ("swap", "same_direction"):
        fixture["left"], fixture["right"] = fixture["right"], fixture["left"]
        (swapped_spatial, swapped_motion, swapped_weights), _ = _native(
            fixture, tmp_path
        )
        np.testing.assert_array_equal(swapped_spatial, spatial)
        np.testing.assert_allclose(swapped_motion, motion[[1, 0, 2]], atol=2e-15)
        np.testing.assert_allclose(swapped_weights, weights[[1, 0, 2]], atol=2e-15)
    assert receipt["capacity_alias_finite_capture_revocation_gates"]


@pytest.mark.parametrize(
    "case",
    [
        "coincident",
        "point_center",
        "wrong_measure",
        "wrong_weights",
        "negative_measure",
        "zero_measure_nonzero_weight",
        "negative_weight",
        "overflowing_spatial_jets",
        "invalid_ao_record",
        "fractional_ao_record",
        "invalid_primitive_range",
        "invalid_polynomial_count",
        "invalid_power",
        "invalid_exponent",
        "nonfinite",
    ],
)
def test_native_geometry_rejects_invalid_primal_without_publication(
    tmp_path: Path, case: str
) -> None:
    fixture = _fixture()
    if case == "coincident":
        fixture["centers"][1] = fixture["centers"][0]
    elif case == "point_center":
        fixture["points"][0] = fixture["centers"][0]
    elif case == "wrong_measure":
        fixture["atomic"][0] *= 2
    elif case == "wrong_weights":
        fixture["weights"][0] += 0.1
    elif case == "negative_measure":
        fixture["atomic"][0] = -0.1
    elif case == "zero_measure_nonzero_weight":
        fixture["atomic"][0] = 0
    elif case == "negative_weight":
        fixture["weights"][0] = -0.1
    elif case == "overflowing_spatial_jets":
        fixture["primitives"][:, 1] = 1e308
    elif case == "invalid_ao_record":
        fixture["records"][0, 0] = len(fixture["centers"])
    elif case == "fractional_ao_record":
        fixture["records"][0, 0] = 0.5
    elif case == "invalid_primitive_range":
        fixture["records"][0, 2] = len(fixture["primitives"]) + 1
    elif case == "invalid_polynomial_count":
        fixture["records"][0, 3] = 4
    elif case == "invalid_power":
        fixture["records"][0, 4] = 4
    elif case == "invalid_exponent":
        fixture["primitives"][0, 0] = 0
    elif case == "nonfinite":
        fixture["points"][0, 0] = np.nan
    _native(fixture, tmp_path, reject=True)


@pytest.mark.parametrize("spins", [1, 2])
@pytest.mark.parametrize("fitted", [False, True])
def test_actual_wb97mv_native_quadrature_geometry(spins: int, fitted: bool) -> None:
    """Borrow real converged native RKS/UKS Direct/DF owners, not copied labels."""
    executable = os.environ.get("GENERATIVEQC_KS_WB97MV_GRID_PROBE")
    if not executable:
        pytest.skip("set GENERATIVEQC_KS_WB97MV_GRID_PROBE inside finite Slurm job")
    process = subprocess.run(
        [
            str(Path(executable).resolve()),
            "rks" if spins == 1 else "uks",
            "df-geometry" if fitted else "geometry",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
        env=dict(
            os.environ,
            PATH="/nonexistent",
            PYTHONHOME="/nonexistent",
            PYTHONPATH="/nonexistent",
        ),
    )
    assert process.returncode == 0, process.stderr
    result = json.loads(process.stdout)
    atoms, primitives, nao, points = (
        result[name] for name in ("atoms", "primitives", "nao", "point_count")
    )
    basis = np.array(result["basis"])
    fixture = {
        "centers": basis[: 3 * atoms].reshape(atoms, 3),
        "primitives": basis[3 * atoms : 3 * atoms + 2 * primitives].reshape(
            primitives, 2
        ),
        "records": basis[3 * atoms + 2 * primitives :].reshape(nao, 16),
        "points": np.array(result["points"]).reshape(points, 3),
        "owner": np.repeat(np.arange(atoms), result["points_per_atom"]),
        "iterations": result["partition_iterations"],
        "atomic": np.array(result["atomic"]),
        "left": np.array(result["left"]).reshape(atoms, 3),
        "right": np.array(result["right"]).reshape(atoms, 3),
    }
    np.testing.assert_allclose(
        np.array(result["weights"]) / fixture["atomic"],
        _partition(fixture) / fixture["atomic"],
        atol=3e-15,
        rtol=3e-11,
    )
    expected = _gaussians(fixture, _indices(3))
    np.testing.assert_array_equal(
        np.array(result["point_directions"]).reshape(2, points, 3),
        np.stack(
            (fixture["left"][fixture["owner"]], fixture["right"][fixture["owner"]])
        ),
    )
    np.testing.assert_allclose(
        np.array(result["spatial"]).reshape(20, points, nao),
        expected,
        atol=3e-13,
        rtol=3e-12,
    )
    np.testing.assert_allclose(
        np.array(result["geometry_ao"]).reshape(3, 4, points, nao),
        _ao_motion(fixture, expected),
        atol=3e-13,
        rtol=3e-12,
    )
    steps = [_wide_weight_differences(fixture, step) for step in (0.002, 0.001)]
    np.testing.assert_allclose(
        np.array(result["geometry_weights"]).reshape(3, points),
        (4 * steps[1] - steps[0]) / 3,
        atol=2e-8,
        rtol=2e-6,
    )
    assert result["revoked_without_publication"]
    assert result["geometry_action_pairs"] == points * atoms * (atoms - 1) // 2


@pytest.mark.parametrize("point_tile", [1, 4, 1024])
def test_native_adjusted_ragged_signed_geometry(
    tmp_path: Path, point_tile: int
) -> None:
    """V4 topology and signed measures share independent first/mixed FD gates."""
    fixture = _fixture(points_per_atom=4)
    keep = np.array([0, 1, 4, 5, 6, 8, 9, 10, 11])
    for name in ("points", "owner", "atomic"):
        fixture[name] = fixture[name][keep]
    fixture["atomic"][::3] *= -1
    fixture["offsets"] = np.array([0, 2, 5, 9])
    fixture["radii"] = np.array([0.66, 1.14, 2.55])
    fixture["weights"] = _partition(fixture)
    (jets, ao, weights), receipt = _native(fixture, tmp_path, point_tile=point_tile)
    expected_jets = _gaussians(fixture, _indices(3))
    np.testing.assert_allclose(jets, expected_jets, atol=2e-12, rtol=2e-12)
    np.testing.assert_allclose(
        ao, _ao_motion(fixture, expected_jets), atol=2e-12, rtol=2e-12
    )
    errors = [
        np.max(np.abs(weights - _weight_differences(fixture, step)))
        for step in (1e-3, 3e-4, 1e-4)
    ]
    assert errors[-1] < 2e-8 and errors[-1] < errors[0] / 30
    assert receipt["capacity_alias_finite_capture_revocation_gates"]
