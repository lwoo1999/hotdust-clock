"""Exercise partial runs, restart, failure isolation and checkpoint integrity."""

import json
import os
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from qsokit.spectra.composite import WW
from qsokit.spectra.lines import load_p0s

from hotdust_clock.oii.checkpoints import Unit, digest, read_record, unit_path
from hotdust_clock.sample.table import LOG_MBH, OII_BIN, SOURCE_ID, Z
from test_b_cat3d import make_fixture


def call(module, args, *, expected=0):
    env = os.environ.copy()
    env.pop("KMP_AFFINITY", None)
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[name] = "1"
    result = subprocess.run(
        [sys.executable, "-m", module, *map(str, args)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert result.returncode == expected, result.stderr + result.stdout
    return json.loads(result.stdout.strip().splitlines()[-1])


def outputs(directory):
    return {
        p.name: json.loads(p.read_text())
        for p in directory.glob("*.json")
        if p.name != "worker_affinity.json"
    }


def config_path(tmp_path):
    cfg = yaml.safe_load(Path("config/paper.yaml").read_text())
    cfg["bins"]["oii"] = 1
    cfg["oii"]["mcmc"].update(n_bootstrap=3, n_walkers=24, n_steps=4, discard=1, thin=1)
    cfg["robustness"]["cat3d"].update(refine_ns=[2, 4, 8], main_n=4)
    cfg["robustness"]["host_starlight"].update(n_draws=1, coherent_multipliers=[1.0])
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_bootstrap_mcmc_partial_resume(tmp_path):
    cfg = config_path(tmp_path)
    ids = [f"sdss:1-2-{i}" for i in range(1, 9)]
    rng = np.random.default_rng(42)
    signal = (
        1
        + 0.4 * np.exp(-(((WW - 0.3727) / 0.0007) ** 2))
        + 0.3 * np.exp(-(((WW - 0.3426) / 0.001) ** 2))
    )
    specm = np.empty((len(ids), 2, WW.size))
    specm[:, 0] = signal + rng.normal(0, 0.02, (len(ids), WW.size))
    specm[:, 1] = 0.03
    spectra = tmp_path / "specm.npy"
    np.save(spectra, specm)
    ids_file, bins_file = tmp_path / "ids.parquet", tmp_path / "bins.parquet"
    pd.DataFrame({SOURCE_ID: ids}).to_parquet(ids_file)
    pd.DataFrame({SOURCE_ID: ids, OII_BIN: [0] * len(ids)}).to_parquet(bins_file)
    p0s = tmp_path / "p0s.npy"
    np.save(p0s, load_p0s())
    shared = [
        "--spectra",
        spectra,
        "--ids",
        ids_file,
        "--bins",
        bins_file,
        "--config",
        cfg,
        "--workers",
        2,
    ]
    complete, resumed = tmp_path / "complete", tmp_path / "resumed"
    for stage in ("bootstrap", "mcmc"):
        options = ["--p0s", p0s, "--mcmc-seed", 14] if stage == "mcmc" else []
        call("hotdust_clock.oii.jobs", [stage, *shared, "--output", complete, *options])
        partial = call(
            "hotdust_clock.oii.jobs",
            [stage, *shared, "--output", resumed, *options, "--max-new", 1],
        )
        assert len(partial["completed"]) == 1
        rest = call(
            "hotdust_clock.oii.jobs", [stage, *shared, "--output", resumed, *options]
        )
        assert len(rest["skipped"]) == 1
        assert outputs(complete / stage) == outputs(resumed / stage)
    before = outputs(resumed / "bootstrap")
    specm[0, 0, 0] += 1
    np.save(spectra, specm)
    stale = call(
        "hotdust_clock.oii.jobs",
        ["bootstrap", *shared, "--output", resumed],
        expected=1,
    )
    assert len(stale["conflicts"]) == 3
    assert outputs(resumed / "bootstrap") == before


def make_source_products(tmp_path):
    grid, phot, _, baseline, cache = make_fixture(tmp_path, censored=True)
    del grid
    source2 = replace(phot, source_id="desi:12345")
    all_phot = (phot, source2)
    sources = pd.DataFrame(
        [{SOURCE_ID: p.source_id, Z: p.z, LOG_MBH: 8.9} for p in all_phot]
    )
    long = pd.DataFrame(
        [
            {SOURCE_ID: p.source_id, Z: p.z, **asdict(b)}
            for p in all_phot
            for b in p.bands
        ]
    )
    per_mass = pd.DataFrame(
        [
            {SOURCE_ID: p.source_id, "band": b.band, "host_fnu_jy_per_msun": 1e-17}
            for p in all_phot
            for b in p.bands
        ]
    )
    baseline_row = vars(baseline)
    fits = pd.DataFrame([{SOURCE_ID: p.source_id, **baseline_row} for p in all_phot])
    paths = {}
    for name, frame in (
        ("sources", sources),
        ("phot", long),
        ("mass", per_mass),
        ("fits", fits),
    ):
        path = tmp_path / f"{name}.parquet"
        frame.to_parquet(path)
        paths[name] = path
    return paths, cache


@pytest.mark.parametrize("kind", ["host", "cat3d"])
def test_source_jobs_partial_resume(tmp_path, kind):
    cfg = config_path(tmp_path)
    paths, cache = make_source_products(tmp_path)
    common = [
        kind,
        "--config",
        cfg,
        "--sources",
        paths["sources"],
        "--photometry",
        paths["phot"],
        "--workers",
        2,
    ]
    options = (
        ["--host-per-mass", paths["mass"]]
        if kind == "host"
        else ["--fits", paths["fits"], "--grid-cache", cache]
    )
    complete, resumed = tmp_path / "complete", tmp_path / "resumed"
    call("hotdust_clock.robustness.jobs", [*common, "--output", complete, *options])
    first = call(
        "hotdust_clock.robustness.jobs",
        [*common, "--output", resumed, *options, "--max-new", 1],
    )
    assert len(first["completed"]) == 1
    second = call(
        "hotdust_clock.robustness.jobs", [*common, "--output", resumed, *options]
    )
    assert len(second["skipped"]) == 1
    assert outputs(complete) == outputs(resumed)


def test_checkpoint_detects_tamper_and_stale(tmp_path):
    unit = Unit("a", digest({"x": 1}), {})
    result = {"x": 1}
    record = {
        "key": "a",
        "input_hash": unit.input_hash,
        "status": "ok",
        "result": result,
        "result_hash": digest(result),
    }
    path = unit_path(tmp_path, unit.key)
    path.write_text(json.dumps(record))
    assert read_record(path, unit)["result"] == result
    record["result"]["x"] = 2
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="checksum"):
        read_record(path, unit)
    with pytest.raises(ValueError, match="changed"):
        read_record(path, Unit("a", digest({"x": 2}), {}))


def test_failed_source_does_not_prevent_other_source(tmp_path):
    cfg = config_path(tmp_path)
    paths, _ = make_source_products(tmp_path)
    mass = pd.read_parquet(paths["mass"])
    bad_source = mass[SOURCE_ID].iloc[0]
    mass = mass.loc[~((mass[SOURCE_ID] == bad_source) & (mass["band"] == "wise_w1"))]
    mass.to_parquet(paths["mass"])
    args = [
        "host",
        "--config",
        cfg,
        "--sources",
        paths["sources"],
        "--photometry",
        paths["phot"],
        "--workers",
        2,
        "--host-per-mass",
        paths["mass"],
        "--output",
        tmp_path / "out",
    ]
    report = call("hotdust_clock.robustness.jobs", args, expected=1)
    assert len(report["completed"]) == 1 and len(report["failed"]) == 1
    records = outputs(tmp_path / "out")
    assert sorted(row["status"] for row in records.values()) == ["error", "ok"]
    retry = call("hotdust_clock.robustness.jobs", args, expected=1)
    assert len(retry["failed"]) == len(retry["skipped"]) == 1


def _slow_worker(payload, _state):
    import time

    time.sleep(0.3)
    return {"value": payload["value"] ** 2}


def _interrupt_demo(directory):
    from hotdust_clock.oii.checkpoints import run_units

    units = [Unit(str(i), digest({"value": i}), {"value": i}) for i in range(5)]
    run_units(units, directory, work=_slow_worker, n_proc=1)


def test_actual_interruption_resume(tmp_path):
    import signal
    import time

    resumed, complete = tmp_path / "resumed", tmp_path / "complete"
    env = os.environ.copy()
    env.pop("KMP_AFFINITY", None)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path("tests").resolve()), str(Path("src").resolve())]
        + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    )
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[key] = "1"
    command = [
        sys.executable,
        "-c",
        "from test_b_jobs import _interrupt_demo; "
        "import sys; _interrupt_demo(sys.argv[1])",
    ]
    proc = subprocess.Popen([*command, str(resumed)], env=env, start_new_session=True)
    deadline = time.monotonic() + 30
    try:
        while time.monotonic() < deadline:
            if resumed.exists() and outputs(resumed):
                break
            if proc.poll() is not None:
                pytest.fail("job exited before interruption")
            time.sleep(0.01)
        else:
            pytest.fail("no completed unit before timeout")
        assert proc.poll() is None
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=10)
    subprocess.run([*command, str(resumed)], env=env, check=True, timeout=30)
    subprocess.run([*command, str(complete)], env=env, check=True, timeout=30)
    assert len(outputs(resumed)) == 5
    assert outputs(resumed) == outputs(complete)
