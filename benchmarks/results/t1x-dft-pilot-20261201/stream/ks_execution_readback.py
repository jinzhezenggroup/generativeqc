"""Translate the host selection receipt on an ordinary CUDA KS result."""

from __future__ import annotations


def execution_observation(row: dict, arm: str, *, require_shared_gate: bool = False) -> dict:
    """Check the untraced metadata before assigning engagement to a call."""
    if row.get("status") != "returned":
        raise ValueError("the endpoint did not return")
    selection = row.get("native_ks_execution")
    if not isinstance(selection, dict):
        raise ValueError("untraced native KS selection is unavailable")
    scalar_names = (
        "scf_tile_points", "force_tile_points", "exact_erf_actions",
        "geometry_rys_actions", "gpu_replay_erf_actions", "xc_builds",
        "indexed_xc_builds", "occupied_xc_provisional_builds", "warm_energy_rebase_builds",
    )
    if any(type(selection.get(name)) is not int or selection[name] < 0 for name in scalar_names):
        raise ValueError("untraced native KS sizes or counts are missing")
    flag_names = (
        "full_range_packed_by_policy", "erf_packed_by_policy", "df_erf_response_refused",
        "capacity_spectral_panel", "compact_xc_eligible", "compact_xc_force_matched",
        "compact_xc_descended",
    )
    if any(type(selection.get(name)) is not bool for name in flag_names):
        raise ValueError("untraced native KS selections are missing")
    shared_gate = selection.get("compact_range_df_eligible")
    if type(shared_gate) is not bool and (require_shared_gate or shared_gate is not None):
        raise ValueError("untraced compact range-separated DF eligibility is unavailable")
    for name in ("full_range_storage", "erf_storage"):
        if name not in selection or (
            selection[name] is not None
            and (type(selection[name]) is not int or selection[name] not in (0, 1, 2))
        ):
            raise ValueError("unknown native DF storage enum")
    if "erf_force_panel" not in selection or (
        selection["erf_force_panel"] is not None
        and (type(selection["erf_force_panel"]) is not int or selection["erf_force_panel"] <= 0)
    ):
        raise ValueError("invalid native erf response panel")
    if arm not in ("gqc-df", "gqc-direct"):
        raise ValueError(f"invalid native KS arm {arm!r}")
    if arm == "gqc-df" and selection["full_range_storage"] is None:
        raise ValueError("the native DF result has no full-range storage selection")

    full_packed = selection["full_range_storage"] == 2
    erf_packed = selection["erf_storage"] == 2
    full_by_policy = selection["full_range_packed_by_policy"]
    erf_by_policy = selection["erf_packed_by_policy"]
    panel = selection["erf_force_panel"]
    capacity_panel = selection["capacity_spectral_panel"]
    if shared_gate is False and any((full_by_policy, erf_by_policy, capacity_panel,
                                     selection["compact_xc_eligible"])):
        raise ValueError("compact rule engaged outside its native envelope")
    if (full_by_policy and not full_packed) or (erf_by_policy and not erf_packed):
        raise ValueError("the published compact DF owner is not packed-single")
    if capacity_panel and (not erf_by_policy or panel is None):
        raise ValueError("the capacity panel has no qualified packed erf owner")

    scf_tile, force_tile = selection["scf_tile_points"], selection["force_tile_points"]
    xc, rebase = selection["xc_builds"], selection["warm_energy_rebase_builds"]
    indexed = selection["indexed_xc_builds"]
    provisional = selection["occupied_xc_provisional_builds"]
    if (
        min(scf_tile, force_tile, xc) <= 0 or type(row.get("fock_builds")) is not int
        or xc + rebase != row["fock_builds"] or max(indexed, provisional) > xc
    ):
        raise ValueError("executed XC work differs from the physical Fock record")
    compact = selection["compact_xc_eligible"]
    matched = selection["compact_xc_force_matched"]
    descended = selection["compact_xc_descended"]
    if descended != (compact and scf_tile < 8192) or (matched and (not compact or force_tile != scf_tile)):
        raise ValueError("compact XC tile metadata disagrees with the executed tiles")
    if compact and scf_tile != 8192 and indexed:
        raise ValueError("indexed compact Vxc used outside its SCF tile")

    exact = selection["exact_erf_actions"]
    geometry = selection["geometry_rys_actions"]
    replay = selection["gpu_replay_erf_actions"]
    if geometry + replay > exact:
        raise ValueError("erf action subsets exceed the submitted exact operator")
    df_exact = arm == "gqc-df" and exact > 0
    refused = arm == "gqc-df" and selection["df_erf_response_refused"]
    if (refused and not df_exact) or (df_exact and selection["erf_storage"] is not None):
        raise ValueError("the exact DF correction has an inconsistent owner selection")
    return {
        "shared_gate_eligible": shared_gate,
        "engaged": {
            "a_full_range_selected": full_by_policy,
            "a_erf_selected": erf_by_policy,
            "full_range_packed_single": full_packed,
            "erf_packed_single": erf_packed,
            "b_capacity_sized_panel": capacity_panel and panel > 64,
            "c_compact_eligible": compact,
            "c_scf_tile_8192": compact and scf_tile == 8192,
            "c_matched_force_tile": matched,
            "c_matched_force_tile_8192": matched and force_tile == 8192,
            "c_indexed_vxc": compact and scf_tile == 8192 and indexed == xc,
            "c_descent_below_8192": descended,
            "c_force_below_8192": compact and force_tile < 8192,
            "df_exact_erf_fallback": df_exact,
            "df_erf_response_refused": refused,
            "df_retained_exact_erf": df_exact and replay == exact,
            "df_mixed_exact_erf_replay": df_exact and 0 < replay < exact,
            "direct_geometry_rys": arm == "gqc-direct" and 0 < geometry == exact,
            "direct_mixed_geometry_rys": arm == "gqc-direct" and 0 < geometry < exact,
        },
        "execution": {
            "physical_xc_builds": xc,
            "warm_energy_rebase_builds": rebase,
            "indexed_physical_builds": indexed,
            "occupied_xc_provisional": provisional,
        },
    }
