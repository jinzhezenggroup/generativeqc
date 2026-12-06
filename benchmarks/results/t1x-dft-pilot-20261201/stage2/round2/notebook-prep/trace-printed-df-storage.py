"""Inventory printed DF conditions or capture an untimed storage trace for one."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess


def read(path):
    return json.loads(path.read_text())


def eligible(shape):
    return (
        64 <= shape["nao"] <= 124 and 376 <= shape["naux"] <= 761
        and shape.get("orbital_l_max", 2) <= 2 and shape.get("auxiliary_l_max", 4) <= 4
    )


def inventory(shapes, envelope):
    """Describe scope. Input labels choose fixtures; they never select a storage plan."""
    fixtures = {}

    def register(name, shape, role):
        if eligible(shape):
            fixtures[name] = {"shape": shape, "role": role, "variants":
                              ["W", "N"] if role == "full-and-erf" else ["W"]}

    for name, shape in shapes["water_clusters"].items():
        label = name.split("/")[0]
        role = {"wb97m-v": "full-and-erf", "pbe": "pure-j", "r2scan": "pure-j"}.get(label, "full")
        register("water/" + name, shape, role)
    for cohort, records in shapes["cbs_ri_jk"].items():
        for name, paths in records.items():
            for path in paths:
                # The archived routine tuples lack l_max and are all too small.
                if path["orbital"].lower() == "cc-pvdz":
                    register(f"cbs/{cohort}/{name}/{path['orbital']}", path, "ri-jk-reference")
    for family in ("sgdml_full_df", "df_ccsdt_single_basis"):
        for name, shape in shapes[family].items():
            register(f"{family}/{name}", shape, "ri-jk-reference")
    for name, row in shapes["crbh20"]["owners"].items():
        register(f"{name}/cc-pvdz", row["cc-pvdz"], "ri-jk-reference")
    tune = {row["id"]: row for row in envelope["tune"]["rows"]}
    for case in ("t1x:C6H12O/rxn5941:9", "t1x:C6H12O/rxn5941:1941"):
        row = tune[case]
        if not row["inside"]:
            raise ValueError(f"unqualified Transition1x fixture: {case}")
        for functional in ("wb97x", "wb97mv"):
            for level in (3, 5):
                fixtures[f"transition1x/{functional}/L{level}/{case}"] = {
                    "shape": row, "role": "full-and-erf", "variants": ["W", "N"],
                }
    return fixtures


def progress(path):
    scopes = {}
    for line in path.read_text().splitlines():
        event = json.loads(line)
        if event["event"] == "BEGIN":
            scopes[event["id"]] = dict(
                name=event["name"], parent=event["parent"], values={}, status=None,
            )
        elif event["event"] == "VALUE":
            scopes[event["id"]]["values"][event["key"]] = event["value"]
        elif event["event"] == "END":
            scopes[event["id"]]["status"] = event["status"]
    if any(not scope["status"] for scope in scopes.values()):
        raise ValueError("incomplete native trace")
    return scopes


def summarize(path):
    scopes = progress(path)
    owners, quotes, correlation = [], [], []
    for index, scope in scopes.items():
        name, values = scope["name"], scope["values"]
        if name in {"prepared_df_resource_policy", "df_resource_policy"}:
            quotes.append(dict(scope_id=index, **scope))
        if name in {"df_correlation_source", "reuse_primary_after_fitted_lr_response_refusal"}:
            correlation.append(dict(scope_id=index, **scope))
        if name != "metric_factorization":
            continue
        fields = {k.removeprefix("diagnostic_metric_"): v for k, v in values.items()
                  if k.startswith("diagnostic_metric_")}
        if fields.keys() != {"naux", "rank", "full_rank", "response_valid", "storage", "erf_owner"}:
            raise ValueError(f"native metric metadata is missing at scope {index}: {fields}")
        plan = scopes[scope["parent"]]
        if plan["name"] != "df_plan_setup":
            raise ValueError("metric metadata has no plan owner")
        owners.append(dict(
            fields, operator="erf" if fields["erf_owner"] else "full",
            plan_scope=scope["parent"], setup_status=plan["status"],
            plan_values=plan["values"],
        ))
    if not owners or not quotes:
        raise ValueError("expected both metric owner observations and checked plan quotes")
    # Budgets remain separately attributed to their scopes. In particular,
    # correlation may borrow the reference metric or create a fresh streamed one.
    return dict(owners=owners, plan_quotes=quotes, other_decisions=correlation)


def launch(args):
    fixtures = read(args.inventory)
    case = fixtures[args.condition]
    if args.variant not in case["variants"]:
        raise ValueError(f"{args.condition} is outside variant {args.variant}")
    receipt = read(args.command)
    if receipt["condition"] != args.condition:
        raise ValueError("command receipt is for a different condition")
    # Use the recorded engine invocation from the published condition, not a
    # different functional, reference or basis. Its input hashes must be pinned.
    if not receipt["inputs"]:
        raise ValueError("missing pinned fixture inputs")
    for filename, digest in receipt["inputs"].items():
        path = Path(filename)
        if any(part.startswith(".env") for part in path.parts):
            raise ValueError("dotenv inputs are forbidden")
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"fixture hash mismatch: {path}")
    if args.condition.startswith("transition1x/"):
        manifest = read(args.tune_manifest)
        blocks = manifest["blocks"]
        sid = case["shape"]["id"]
        stream = case["shape"]["stream"]
        blocked = {row["stream"] for name in ("measure", "extension") for row in blocks[name]}
        admitted = {r["id"] for row in blocks["tune"] if row["stream"] == stream
                    for r in row["samples"]}
        if stream in blocked or sid not in admitted or sid not in receipt["argv"]:
            raise ValueError("expected an isolated counted tune input")
    args.output.mkdir()
    trace = args.output / "progress.jsonl"
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("GENERATIVEQC_DIAG_", "GENERATIVEQC_DF_TRACE",
                               "GENERATIVEQC_DF_HOST_TRACE", "GENERATIVEQC_DF_PROGRESS_TRACE"))}
    env.update(GENERATIVEQC_DF_PROGRESS_TRACE=str(trace.resolve()), THREADS="1")
    with (args.output / "endpoint.log").open("x") as log:
        subprocess.run(receipt["argv"], cwd=receipt["cwd"], env=env, check=True,
                       stdout=log, stderr=subprocess.STDOUT)
    result = dict(condition=args.condition, variant=args.variant, **case, **summarize(trace))
    (args.output / "storage.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command_mode")
    preparation = commands.add_parser("inventory")
    preparation.add_argument("shapes", type=Path)
    preparation.add_argument("envelope", type=Path)
    capture = commands.add_parser("capture")
    capture.add_argument("inventory", type=Path)
    capture.add_argument("condition")
    capture.add_argument("variant", choices=("W", "N"))
    capture.add_argument("command", type=Path)
    capture.add_argument("output", type=Path)
    capture.add_argument("--tune-manifest", type=Path)
    args = parser.parse_args()
    if args.command_mode == "inventory":
        print(json.dumps(inventory(read(args.shapes), read(args.envelope)), indent=2))
    else:
        launch(args)


if __name__ == "__main__":
    main()
