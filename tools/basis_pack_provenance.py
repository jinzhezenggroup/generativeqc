"""Authenticate reference data frozen against the original three-basis pack."""

import hashlib
import json
from pathlib import Path


def original_basis_pack_sha256(path: Path) -> str:
    """Hash the original records and metadata using their published LF encoding."""
    pack = json.loads(path.read_text(encoding="utf-8"))
    snapshot = {
        "schema_version": pack["schema_version"],
        "source": pack["source"],
        "maximum_element": pack["maximum_element"],
        "bases": {
            name: pack["bases"][name] for name in ("def2-svp", "def2-tzvp", "sto-3g")
        },
    }
    return hashlib.sha256(
        (json.dumps(snapshot, indent=2, sort_keys=True) + "\n").encode()
    ).hexdigest()
