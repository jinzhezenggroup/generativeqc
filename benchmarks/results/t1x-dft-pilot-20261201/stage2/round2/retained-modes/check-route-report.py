"""Exercise the readback/report boundary without creating any molecular inputs."""

from pathlib import Path
import sys
import importlib

sys.path.insert(0, str(Path(__file__).resolve().parent))
readback = importlib.import_module("final-route-readback")
report = importlib.import_module("final-route-report")


def event(operation, counters, regions=()):
    return {"operation": operation, "counters": counters, "regions": regions,
            "valid": True, "dropped_regions": 0}


def scope(name, ident, **fields):
    return [dict(name=name, id=ident, event="VALUE", key=k, value=v) for k, v in fields.items()]


def fixture(*, tile=8192, exact=False, rebase=False):
    fitted = not exact
    f4 = fitted
    indexed = fitted and tile == 8192
    force_tile = tile if fitted else 1024
    vxc = 4096 if indexed else 0
    trace = [
        event("cuda_ks_xc_shared", dict(xc_scf_tile_points=tile, xc_indexed_fp64_vxc=int(indexed),
                                        xc_potential_provider_allowance=vxc)),
        event("stationary_force", {"grid_tile_points": force_tile}),
    ]
    if exact:
        trace.append(event("cuda_lr_eri_action", {}, [{"name": "lr_gpu_replay/0"}]))
    else:
        trace.append(event("force_response", dict(response_long_range_operator=1,
                                                   response_capacity_spectral_admitted=int(f4),
                                                   response_spectral_executed_tile=376)))
    progress = (
        scope("ks_xc_tile_selection", 1, selected_scf_tile=tile,
              compact_fitted_range_eligible=int(fitted), compact_force_tile_matched=int(fitted))
        + scope("cuda_xc_potential_binding", 2, tile_points=tile, provider_allowance_bytes=vxc,
                algorithm="indexed-symmetric-cross-gemm" if indexed else "symmetric-cross-generated")
        + scope("prepared_df_value_owner", 3, long_range_operator=0, value_storage=2,
                compact_ks_packing_selected=1)
    )
    if fitted:
        progress += scope("prepared_df_value_owner", 4, long_range_operator=1, value_storage=2,
                          compact_ks_packing_selected=1)
    if rebase:
        progress.append(dict(name="cuda_ks_warm_energy_rebase", event="END", status="returned"))
    return readback.read_call(trace, progress, {"fock_builds": 1 + int(rebase)}, "gqc-df")


def main():
    fitted, exact, descent = fixture(), fixture(tile=4096, exact=True), fixture(tile=4096)
    assert fitted["engaged"]["c_indexed_vxc"] and fitted["engaged"]["b_capacity_sized_panel"]
    assert exact["engaged"]["df_retained_exact_erf"] and not exact["engaged"]["erf_packed_single"]
    assert descent["engaged"]["c_descent_below_8192"] and descent["engaged"]["c_matched_force_tile"]
    assert not descent["engaged"]["c_indexed_vxc"] and not descent["engaged"]["c_matched_force_tile_8192"]
    rebase = fixture(rebase=True)
    assert rebase["execution"]["physical_xc_builds"] == 1
    assert rebase["execution"]["warm_energy_rebase_builds"] == 1
    assert rebase["engaged"]["c_indexed_vxc"]
    common = dict(method="test", arm="gqc-df", level=3, source_revision="fixture", cohort="tune-smoke",
                  library_sha256="fixture", native_source_identity="fixture", fock_builds=1)
    cases = [dict(common, **row, id=str(i), role="production")
             for i, row in enumerate((fitted, exact, descent))]
    cases.append(dict(common, **fitted, id="warmup", role="warmup"))
    cases.append(dict(common, id="missing", role="production", observed=False, reason="missing file"))
    (row,) = report.summarize(cases)
    assert row["attempted"] == 4 and row["trace_observed"] == 3
    assert row["counts"]["c_descent_below_8192"] == {"engaged": 1, "not_engaged": 2}
    assert row["trace_missing"] == [{"id": "missing", "reason": "missing file"}]
    print("PASS fitted, exact, eligible descent, warm energy rebase, warmup omission and missing traces")


if __name__ == "__main__":
    main()
