"""Exercise the reaction-path gate and receipt without running PySCF."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks import pbe_h2_dissociation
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


def test_main_writes_receipt_without_file_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Publish the exact native binary digest with the Python 3.10 API."""
    native_bytes = bytes(range(256)) * 4097
    native_library = tmp_path / "libgenerativeqc.so"
    native_library.write_bytes(native_bytes)
    destination = tmp_path / "receipt.json"
    monkeypatch.setattr(sys, "argv", ["benchmark", "--output", str(destination)])
    monkeypatch.delattr(hashlib, "file_digest", raising=False)
    monkeypatch.setattr(pbe_h2_dissociation, "qualify", lambda: {"method": "PBE"})
    monkeypatch.setattr(
        pbe_h2_dissociation._native,
        "load_library",
        lambda *, device: SimpleNamespace(_name=str(native_library)),
    )

    pbe_h2_dissociation.main()

    receipt = json.loads(destination.read_text(encoding="utf-8"))
    assert receipt["method"] == "PBE"
    assert receipt["native_library_sha256"] == hashlib.sha256(native_bytes).hexdigest()


def test_main_rejects_retained_output_before_qualification(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Report an argparse usage error without starting the reference calculation."""
    destination = pbe_h2_dissociation.ROOT / "benchmarks/results/pbe_h2/receipt.json"
    monkeypatch.setattr(sys, "argv", ["benchmark", "--output", str(destination)])
    monkeypatch.setattr(
        pbe_h2_dissociation,
        "qualify",
        lambda: pytest.fail("retained output reached qualification"),
    )

    with pytest.raises(SystemExit) as error:
        pbe_h2_dissociation.main()

    assert error.value.code == 2
    assert "invalid raw_output_path value" in capsys.readouterr().err
