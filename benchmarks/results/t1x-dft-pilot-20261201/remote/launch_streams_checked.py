"""Verify and record the environment passed to each frozen timing worker."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

CONFIG_ONLY = ("GENERATIVEQC_", "GPU4PYSCF_", "PYSCF_")
CONTAINER_ALLOWED = ("CUPY_", "CUDA_")


def tracked(environment):
    return {key: val for key, val in environment.items() if key.startswith(CONFIG_ONLY + CONTAINER_ALLOWED)}


def capture_baseline(path):
    with path.open("x") as handle:
        json.dump({k: v for k, v in tracked(os.environ).items() if k.startswith(CONTAINER_ALLOWED)},
                  handle, sort_keys=True, indent=2)
        handle.write("\n")


def verify_environment(environment, configured, baseline):
    observed = tracked(environment)
    allowed = {**baseline, **tracked(configured)}
    unexpected = sorted(key for key, value in observed.items() if key not in allowed or allowed[key] != value)
    if unexpected:
        raise ValueError(f"unconfigured timing environment variables: {', '.join(unexpected)}")
    return observed


def check_config(config_path, baseline_file, arm_list):
    cfg = json.loads(config_path.read_text())
    treatments = {arm.replace(":", "-"): arm.split(":")[0] for arm in arm_list.split(",")}
    baseline = json.loads(baseline_file.read_text())
    if any(not key.startswith(CONTAINER_ALLOWED) for key in baseline):
        raise ValueError("container baseline may contain only CUDA and CuPy variables")
    configured = {engine: {**cfg["environment"], **cfg["arm_environment"][engine]}
                  for engine in set(treatments.values())}
    for engine, settings in configured.items():
        dynamic = {"CUPY_CACHE_DIR"}
        if engine == "gqc":
            dynamic.update(("GENERATIVEQC_STATIONARY_CACHE", "GENERATIVEQC_JIT_SCCACHE_ROOT"))
        merged = {**os.environ, **settings}
        verify_environment({k: v for k, v in merged.items() if k not in dynamic}, settings, baseline)
    return treatments, baseline, configured


def launch_streams(driver, argv, baseline_file, receipt):
    config_path, out_root, arm_list = Path(argv[0]), Path(argv[7]), argv[9]
    treatments, baseline, configured = check_config(config_path, baseline_file, arm_list)

    def checked_call(command, *, env, **kwargs):
        options = dict(zip(command[4::2], command[5::2]))
        # Every worker argv contains these value-taking options before any
        # trailing switches. arm flags are distinguished by the output name.
        engine = options["--engine"]
        output = Path(options["--out"])
        arm = output.name.rsplit("--", 1)[1]
        if output.parent != out_root or treatments.get(arm) != engine:
            raise ValueError(f"unexpected timing worker output {output}")
        cache_root = os.environ.get("CACHE_ROOT")
        cache = str(Path(cache_root) / arm) if cache_root else str(output)
        expected = {**configured[engine], "CUPY_CACHE_DIR": cache + "-cupy-cache"}
        if engine == "gqc":
            expected["GENERATIVEQC_STATIONARY_CACHE"] = cache + "-runtime-cache"
            expected["GENERATIVEQC_JIT_SCCACHE_ROOT"] = cache + "-jit-owners"
        observed = verify_environment(env, expected, baseline)
        if any(observed.get(key) != val for key, val in tracked(expected).items()):
            raise ValueError(f"configured worker environment was not passed for {arm}")
        handle.write(json.dumps({"stream": options["--stream"], "arm": arm, "environment": observed},
                                sort_keys=True) + "\n")
        handle.flush()
        return subprocess.call(command, env=env, **kwargs)

    module_spec = importlib.util.spec_from_file_location("_frozen_run_streams", driver)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    previous_argv = sys.argv
    with receipt.open("x") as handle:
        handle.write(json.dumps({"container_baseline": baseline}, sort_keys=True) + "\n")
        sys.argv = [str(driver), *argv]
        module.subprocess = SimpleNamespace(call=checked_call, STDOUT=subprocess.STDOUT)
        try:
            return module.main()
        finally:
            sys.argv = previous_argv


def main():
    action, *args = sys.argv[1:]
    if action == "baseline":
        (path,) = args
        capture_baseline(Path(path))
    elif action == "check":
        config, baseline, arms = args
        check_config(Path(config), Path(baseline), arms)
    elif action == "run":
        driver, baseline, receipt, *argv = args
        raise SystemExit(launch_streams(Path(driver), argv, Path(baseline), Path(receipt)))
    else:
        raise ValueError(f"unknown stream launcher action {action}")


if __name__ == "__main__":
    main()
