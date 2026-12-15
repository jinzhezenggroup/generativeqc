"""Tests for tools/web_compute_server.py (optional native backend for Web Workbench)."""

from __future__ import annotations

import http.client
import json
import math
import secrets
import threading
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from tools.web_compute_server import create_server

if TYPE_CHECKING:
    from collections.abc import Iterator


@contextmanager
def _running_server(**kwargs: Any) -> Iterator[int]:
    server = create_server(host="127.0.0.1", port=0, device="cpu", **kwargs)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield port
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _request(
    port: int,
    path: str,
    *,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], dict[str, Any] | None]:
    raw = None if body is None else json.dumps(body).encode("utf-8")
    req_headers = dict(headers or {})
    if raw is not None:
        req_headers.setdefault("Content-Type", "application/json")
        req_headers.setdefault("Content-Length", str(len(raw)))
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        conn.request(method, path, body=raw, headers=req_headers)
        resp = conn.getresponse()
        text = resp.read().decode("utf-8")
        parsed = json.loads(text) if text else None
        return resp.status, dict(resp.getheaders()), parsed
    finally:
        conn.close()


def test_health_catalog_and_h2_sto3g_run() -> None:
    with _running_server() as port:
        status, _, health = _request(port, "/health")
        assert status == 200
        assert health is not None
        assert health["ok"] is True
        assert health["device"] == "cpu"
        assert health["threads"] >= 1

        status, _, catalog = _request(port, "/catalog")
        assert status == 200
        assert catalog is not None
        method_names = {entry["name"] for entry in catalog["methods"]}
        assert "rhf" in method_names
        assert "pbe-rks" in method_names
        assert "sto-3g" in catalog["bases"]

        # H2 at 0.740848 Å (~1.4 Bohr), RHF/STO-3G exact energy = -1.116714325 Eh.
        h2_payload = {
            "numbers": [1, 1],
            "coordinates": [0.0, 0.0, 0.0, 0.0, 0.0, 1.4 / 1.8897261259077822],
            "charge": 0,
            "multiplicity": 1,
            "method": "rhf",
            "basis": "sto-3g",
            "withForces": True,
        }
        status, _, result = _request(port, "/run", method="POST", body=h2_payload)
        assert status == 200
        assert result is not None
        assert result["optimized"] is False
        assert math.isclose(result["energy"], -1.1167143251757694, abs_tol=1e-7)
        assert len(result["forces"]) == 6
        assert math.isclose(result["forces"][2], 0.02845406, abs_tol=1e-5)
        assert math.isclose(result["forces"][5], -0.02845406, abs_tol=1e-5)
        assert result["diagnostics"]["electronicIterations"] >= 1
        assert result["serverDevice"] == "cpu"


def test_pbe_ri_df_optimize_and_vibrations() -> None:
    with _running_server() as port:
        # PBE/def2-SVP with lightweight def2-universal-jfit RI/DF on H2.
        df_payload = {
            "numbers": [1, 1],
            "coordinates": [0.0, 0.0, 0.0, 0.0, 0.0, 0.74],
            "charge": 0,
            "multiplicity": 1,
            "method": "pbe-rks",
            "basis": "def2-svp",
            "grid": 3,
            "auxiliaryBasis": "def2-universal-jfit",
            "scfDensityFitting": True,
            "withForces": False,
        }
        status, _, df_res = _request(port, "/run", method="POST", body=df_payload)
        assert status == 200
        assert df_res is not None
        assert df_res["energy"] < -1.15
        assert "ks" in df_res["diagnostics"]
        assert df_res["diagnostics"]["ks"]["gridPoints"] > 0

        # Optimize stretched H2 with RHF/STO-3G (equilibrium bond length ~0.712 Å).
        opt_payload = {
            "numbers": [1, 1],
            "coordinates": [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            "charge": 0,
            "multiplicity": 1,
            "method": "rhf",
            "basis": "sto-3g",
            "solverOptions": {"maxOptSteps": 25},
        }
        status, _, opt_res = _request(
            port, "/optimize", method="POST", body=opt_payload
        )
        assert status == 200
        assert opt_res is not None
        assert opt_res["optimized"] is True
        assert opt_res["residual"] < 3e-4
        bond_ang = abs(opt_res["coordinates"][5] - opt_res["coordinates"][2])
        assert 0.70 < bond_ang < 0.73
        assert len(opt_res["diagnostics"]["geometryEvaluations"]) >= 2

        # Vibrational analysis at optimized H2 geometry.
        vib_payload = {
            "numbers": [1, 1],
            "coordinates": opt_res["coordinates"],
            "charge": 0,
            "multiplicity": 1,
            "method": "rhf",
            "basis": "sto-3g",
            "temperature": 298.15,
        }
        status, _, vib_res = _request(
            port, "/vibrations", method="POST", body=vib_payload
        )
        assert status == 200
        assert vib_res is not None
        assert vib_res["stationary"] is True
        assert vib_res["rigidCount"] == 5
        assert len(vib_res["modes"]) == 1
        assert 4500.0 < vib_res["modes"][0]["frequencyCm1"] < 6000.0
        assert vib_res["thermo"] is not None
        assert vib_res["thermo"]["zpeKJMol"] > 20.0


def test_auth_cors_validation_and_payload_limits() -> None:
    expected_token = secrets.token_urlsafe(16)
    with _running_server(
        token=expected_token,
        allow_origins=("http://127.0.0.1:8765",),
        max_payload_bytes=1024,
    ) as port:
        # Preflight OPTIONS returns CORS headers without auth.
        status, headers, _ = _request(
            port,
            "/run",
            method="OPTIONS",
            headers={"Origin": "http://127.0.0.1:8765"},
        )
        assert status == 204
        assert headers.get("Access-Control-Allow-Origin") == "http://127.0.0.1:8765"

        # Disallowed origin does not receive Access-Control-Allow-Origin.
        status, headers, _ = _request(
            port,
            "/run",
            method="OPTIONS",
            headers={"Origin": "https://evil.example"},
        )
        assert status == 204
        assert "Access-Control-Allow-Origin" not in headers

        # Missing or invalid Bearer token is rejected with 401.
        status, _, body = _request(port, "/health")
        assert status == 401
        assert body is not None and "error" in body

        status, _, _ = _request(
            port, "/health", headers={"Authorization": "Bearer wrong-token"}
        )
        assert status == 401

        auth = {"Authorization": f"Bearer {expected_token}"}
        status, _, health = _request(port, "/health", headers=auth)
        assert status == 200
        assert health is not None and health["ok"] is True

        # Invalid geometry (mismatched coordinate length / invalid atomic number) -> 400.
        for bad_payload in (
            {
                "numbers": [1, 1],
                "coordinates": [0.0, 0.0, 0.0],
                "method": "rhf",
                "basis": "sto-3g",
            },
            {
                "numbers": [0],
                "coordinates": [0.0, 0.0, 0.0],
                "method": "rhf",
                "basis": "sto-3g",
            },
            {
                "numbers": [1, 1],
                "coordinates": [0.0, 0.0, 0.0, 0.0, 0.0, 0.74],
                "method": "rhf",
                "basis": "sto-3g",
                "multiplicity": 0,
            },
        ):
            status, _, err = _request(
                port, "/run", method="POST", body=bad_payload, headers=auth
            )
            assert status == 400
            assert err is not None and "error" in err

        # Oversized payload rejected with 413.
        oversized = {
            "numbers": [1] * 100,
            "coordinates": [0.0] * 300,
            "method": "rhf",
            "basis": "sto-3g",
        }
        status, _, err = _request(
            port, "/run", method="POST", body=oversized, headers=auth
        )
        assert status == 413
        assert err is not None and "error" in err
