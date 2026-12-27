"""Tests for generativeqc.web_server (`generativeqc-serve`, native Web Workbench backend)."""

from __future__ import annotations

import http.client
import json
import math
import secrets
import threading
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import pytest
from generativeqc.web_server import (
    DEFAULT_WEB_URL,
    build_arg_parser,
    build_connect_url,
    create_server,
    is_loopback_origin,
    main,
    resolve_cli_token,
    resolve_cors_origin,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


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
        traj = opt_res["trajectory"]
        assert isinstance(traj, list) and len(traj) >= 2
        assert traj[0]["step"] == 0
        assert len(traj[0]["coordinates"]) == 6
        assert abs(traj[-1]["coordinates"][5] - opt_res["coordinates"][5]) < 1e-5
        assert traj[-1]["energy"] <= traj[0]["energy"]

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


def test_default_cors_and_private_network_access_headers() -> None:
    """Default CORS allows qcweb, GitHub Pages, and any loopback port with PNA headers."""
    assert is_loopback_origin("http://127.0.0.1")
    assert is_loopback_origin("http://127.0.0.1:8765")
    assert is_loopback_origin("http://localhost:5173")
    assert is_loopback_origin("http://[::1]:8080")
    assert not is_loopback_origin("https://evil.example")
    assert not is_loopback_origin("http://127.0.0.1.evil.example")
    assert not is_loopback_origin("file://localhost")
    # Reject CRLF / control-character injection attempts that urlsplit would strip.
    for injected in (
        "http://127.0.0.1\r\nX-Injected: 1",
        "http://localhost:8765\nSet-Cookie: a=b",
        "http://[::1]:8080\r",
        f"{DEFAULT_WEB_URL}\r\nX-Injected: 1",
    ):
        assert not is_loopback_origin(injected)
        assert resolve_cors_origin(injected, None) is None
        assert resolve_cors_origin(injected, (DEFAULT_WEB_URL,)) is None
    assert resolve_cors_origin("http://127.0.0.1:8765", None) == "http://127.0.0.1:8765"
    assert resolve_cors_origin(DEFAULT_WEB_URL, None) == DEFAULT_WEB_URL

    with _running_server() as port:
        for origin in (
            DEFAULT_WEB_URL,
            "https://jinzhezenggroup.github.io",
            "http://127.0.0.1:8765",
            "http://localhost:4173",
            "http://[::1]:9001",
        ):
            status, headers, _ = _request(
                port,
                "/health",
                method="OPTIONS",
                headers={
                    "Origin": origin,
                    "Access-Control-Request-Private-Network": "true",
                },
            )
            assert status == 204
            assert headers.get("Access-Control-Allow-Origin") == origin
            assert headers.get("Access-Control-Allow-Private-Network") == "true"

            status, headers, health = _request(
                port, "/health", headers={"Origin": origin}
            )
            assert status == 200
            assert health is not None and health["ok"] is True
            assert headers.get("Access-Control-Allow-Origin") == origin
            assert headers.get("Access-Control-Allow-Private-Network") == "true"

        for bad_origin in ("https://evil.example", "http://127.0.0.1.evil.example"):
            status, headers, _ = _request(
                port,
                "/health",
                method="OPTIONS",
                headers={
                    "Origin": bad_origin,
                    "Access-Control-Request-Private-Network": "true",
                },
            )
            assert status == 204
            assert "Access-Control-Allow-Origin" not in headers
            assert "Access-Control-Allow-Private-Network" not in headers


def test_installed_wheel_missing_basis_dir_resolves_builtin_aux_basis(
    tmp_path: Path,
) -> None:
    """When examples/web/basis-data is absent (wheel install), native basis_pack works."""
    missing_dir = tmp_path / "no-such-basis-dir"
    with _running_server(basis_dir=missing_dir) as port:
        payload = {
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
        status, _, result = _request(port, "/run", method="POST", body=payload)
        assert status == 200
        assert result is not None
        assert result["energy"] < -1.15


def test_cli_token_connect_url_and_open_flag(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    parser = build_arg_parser()

    # Default CLI auto-generates a secure random Bearer token.
    auto_tok = resolve_cli_token(parser.parse_args([]), parser)
    assert isinstance(auto_tok, str) and len(auto_tok) >= 16

    # Explicit --token is preserved; --no-auth disables auth.
    assert resolve_cli_token(parser.parse_args(["--token", "custom-tok"]), parser) == (
        "custom-tok"
    )
    assert resolve_cli_token(parser.parse_args(["--no-auth"]), parser) is None

    # Combining --no-auth and --token fails cleanly.
    with pytest.raises(SystemExit):
        resolve_cli_token(parser.parse_args(["--no-auth", "--token", "x"]), parser)

    # Connect URL uses https://qcweb.jinzhezeng.group/#backend=... fragment format.
    sample_tok = secrets.token_urlsafe(12)
    url_with_tok = build_connect_url("http://127.0.0.1:8787", token=sample_tok)
    assert (
        url_with_tok
        == f"{DEFAULT_WEB_URL}/#backend=http://127.0.0.1:8787&token={sample_tok}"
    )
    url_no_auth = build_connect_url("http://127.0.0.1:8787", token=None)
    assert url_no_auth == f"{DEFAULT_WEB_URL}/#backend=http://127.0.0.1:8787"

    # main() prints one-click URL and calls webbrowser.open() when --open is passed.
    opened: list[str] = []
    monkeypatch.setattr("generativeqc.web_server.webbrowser.open", opened.append)

    class _DummyEngine:
        device = "cpu"

    class _DummyServer:
        server_address = ("127.0.0.1", 8787)
        engine = _DummyEngine()

        def serve_forever(self) -> None:
            raise KeyboardInterrupt

        def server_close(self) -> None:
            return None

    created_kwargs: dict[str, Any] = {}

    def _fake_create_server(**kwargs: Any) -> _DummyServer:
        created_kwargs.update(kwargs)
        return _DummyServer()

    monkeypatch.setattr("generativeqc.web_server.create_server", _fake_create_server)
    rc = main(["--open", "--device", "cpu"])
    assert rc == 0
    assert created_kwargs["allow_origins"] is None
    assert (
        isinstance(created_kwargs["token"], str) and len(created_kwargs["token"]) >= 16
    )
    assert len(opened) == 1
    assert opened[0].startswith(
        f"{DEFAULT_WEB_URL}/#backend=http://127.0.0.1:8787&token="
    )
    stdout = capsys.readouterr().out
    assert "One-click Web Workbench connect:" in stdout
    assert opened[0] in stdout


def test_ts_optimization_hcn_hnc() -> None:
    """POST /ts converges the HCN <-> HNC triangular transition state with 1 imaginary mode."""
    with _running_server() as port:
        # Near-saddle cyclic guess for HCN <-> HNC isomerization (Å).
        ts_payload = {
            "numbers": [6, 7, 1],
            "coordinates": [-0.59, 0.0, 0.0, 0.59, 0.0, 0.0, 0.15, 1.15, 0.0],
            "charge": 0,
            "multiplicity": 1,
            "method": "gfn2-xtb",
            "basis": "",
            "task": "ts",
            "solverOptions": {"maxOptSteps": 40},
        }
        status, _, res = _request(port, "/ts", method="POST", body=ts_payload)
        assert status == 200
        assert res is not None
        assert res["optimized"] is True
        assert res["task"] == "ts"
        ts = res["ts"]
        assert ts["status"] == "first_order_saddle"
        assert ts["stationaryVerified"] is True
        assert ts["negativeCurvatures"] == 1
        assert ts["gradientMax"] < 4.5e-4
        assert ts["imaginaryCount"] == 1
        assert ts["imaginaryFreqCm1"] is not None
        assert -1800.0 < ts["imaginaryFreqCm1"] < -500.0
        assert res["vibrations"] is not None
        assert len(res["vibrations"]["modes"]) == 3


def test_post_returns_json_500_on_memory_error_and_key_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MemoryError and KeyError in route handlers must return JSON 500 instead of dropping the socket."""
    from generativeqc.web_server import ComputeEngine

    with _running_server() as port:
        for exc_cls, message in (
            (MemoryError, "harmonic mode workspace exceeds budget"),
            (KeyError, "missing_field"),
        ):

            def _raise(
                _self: Any,
                _payload: dict[str, Any],
                _cls: type[Exception] = exc_cls,
                _msg: str = message,
            ) -> Any:
                raise _cls(_msg)

            monkeypatch.setattr(ComputeEngine, "run_vibrations", _raise)
            status, _, body = _request(
                port,
                "/vibrations",
                method="POST",
                body={"numbers": [1, 1], "coordinates": [0.0] * 6},
            )
            assert status == 500
            assert body is not None
            assert message in body["error"]


def test_optimize_line_search_rejects_uphill_steps_with_smaller_force(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Armijo backtracking must never accept an uphill trial step even when force decreases."""
    from types import SimpleNamespace

    import numpy as np
    from generativeqc.web_server import ComputeEngine

    class _FakeCalc:
        def singlepoint(self, atoms: Any, **_kwargs: Any) -> Any:
            # 1D double-well along atom 1 z-coordinate: at z=0.0, E=0.0, g=-1.0;
            # at z=1.0 (full step alpha=1.0), E=+0.5 (UPHILL!) with smaller |g|=0.1;
            # at z=0.5 (alpha=0.5), E=-0.25 (downhill), g=0.0.
            z = atoms[1].position[2]
            if z > 0.75:
                e, gz = 0.5, -0.1
            elif z > 0.25:
                e, gz = -0.25, 0.0
            else:
                e, gz = 0.0, -1.0
            forces = np.array([[0.0, 0.0, gz], [0.0, 0.0, -gz]], dtype=np.float64)
            return SimpleNamespace(
                energy=e,
                forces=forces,
                iterations=1,
                physical_residual_rms=None,
                ks_diagnostic=None,
                correlation=None,
            )

    engine = ComputeEngine(device="cpu")
    monkeypatch.setattr(engine, "_build_calculator", lambda _payload: (_FakeCalc(), 5))
    res = engine.run_optimize(
        {
            "numbers": [1, 1],
            "coordinates": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "method": "rhf",
            "basis": "sto-3g",
            "solverOptions": {"maxOptSteps": 5, "forceTolerance": 1e-4},
        }
    )
    traj_energies = [step["energy"] for step in res["trajectory"]]
    assert all(
        traj_energies[i + 1] <= traj_energies[i] for i in range(len(traj_energies) - 1)
    )
    assert res["energy"] == pytest.approx(-0.25)
