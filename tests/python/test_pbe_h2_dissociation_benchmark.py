"""Protect the reaction-path gate independently of the optional PySCF run."""

import pytest

from benchmarks.pbe_h2_dissociation import qualify_segment


def frame(
    distance: float,
    energy: float,
    force: float,
    identity: str,
    previous: str | None = None,
    relation: str = "same",
) -> dict:
    """Build two smooth branches whose absolute energies differ."""
    forces = [[0.0, 0.0, -force], [0.0, 0.0, force]]
    return {
        "distance_bohr": distance,
        "root": {"identity": identity, "previous": previous, "relation": relation},
        "rks": {"native": {"energy": energy + 0.03, "forces": forces}},
        "uks": {"native": {"energy": energy, "forces": forces}},
    }


@pytest.mark.parametrize("relation", ["same", "spin_equivalent"])
def test_continuous_stretch(relation: str) -> None:
    result = qualify_segment(
        frame(3.6, -1.0, -0.05, "first"),
        frame(3.8, -0.99, -0.05, "second", "first", relation),
    )
    assert result["work_defects_eh"] == pytest.approx({"rks": 0.0, "uks": 0.0})


@pytest.mark.parametrize(
    ("previous", "relation"),
    [(None, "same"), ("another", "same"), ("first", "switched")],
)
def test_rejects_root_splice_even_if_energy_and_force_match(
    previous: str | None, relation: str
) -> None:
    with pytest.raises(RuntimeError, match="unqualified root transition"):
        qualify_segment(
            frame(3.6, -1.0, -0.05, "first"),
            frame(3.8, -0.99, -0.05, "second", previous, relation),
        )


def test_rejects_force_outlier_even_if_energy_and_root_match() -> None:
    right = frame(3.8, -0.99, -0.05, "second", "first")
    right["uks"]["native"]["forces"] = [[0.0, 0.0, 0.5], [0.0, 0.0, -0.5]]
    with pytest.raises(RuntimeError, match="anomalous uks dissociation segment"):
        qualify_segment(frame(3.6, -1.0, -0.05, "first"), right)
