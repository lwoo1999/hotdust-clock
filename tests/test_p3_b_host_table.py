import json

import pytest

from hotdust_clock.oii.checkpoints import Unit, _atomic_json, digest, unit_path
from hotdust_clock.oii.derived import host_refit_draws
from hotdust_clock.robustness.host_table import host_checkpoint_table


def record(path, unit, status, result):
    _atomic_json(
        unit_path(path, unit.key),
        dict(
            version=1,
            key=unit.key,
            input_hash=unit.input_hash,
            status=status,
            result=result,
            result_hash=digest(result),
        ),
    )


def test_conversion_and_input_validation(tmp_path):
    a = Unit("host:sdss:1-2-3", "abc", {})
    b = Unit("host:desi:4", "def", {})
    result = {
        f"draw:{i}": dict(
            draw_id=i,
            host_log_mass_injected=10 + i,
            fit=dict(source_id="sdss:1-2-3", status="ok", log_cf=-0.5, log_l5100=45.0),
        )
        for i in range(2)
    }
    record(tmp_path, a, "ok", result)
    record(tmp_path, b, "error", {"error": "failure"})
    table = host_checkpoint_table(tmp_path, [a, b], n_draws=2)
    draws = host_refit_draws(table, n_draws=2)
    assert len(table) == 4 and len(draws[0]) == 2
    assert (
        draws[1].loc[draws[1].source_id == "sdss:1-2-3", "log_mstar_injected"].iloc[0]
        == 11
    )
    assert draws[0].status.tolist() == ["error", "ok"]
    with pytest.raises(ValueError, match="identity changed"):
        host_checkpoint_table(tmp_path, [Unit(a.key, "changed", {})], n_draws=2)
    path = unit_path(tmp_path, a.key)
    data = json.loads(path.read_text())
    data["result"]["draw:0"]["fit"]["log_cf"] = 7
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="checksum"):
        host_checkpoint_table(tmp_path, [a], n_draws=2)
    path.unlink()
    with pytest.raises(ValueError, match="missing checkpoint"):
        host_checkpoint_table(tmp_path, [a], n_draws=2)


def test_signed_upper_limit_and_qsokit_positive_equivalence():
    from dataclasses import asdict

    import numpy as np
    from qsokit.sed.censoring import neg2loglike_censored
    from qsokit.sed.linear import BandMeasurement, SourcePhotometry
    from scipy.special import log_ndtr

    from hotdust_clock.robustness.host_starlight import inject_photometry

    band = BandMeasurement(
        band="wise_w3",
        fnu_jy=0.5,
        sigma_stat_jy=1.0,
        cal_version="test",
        source="test",
        kind="upper_limit",
        cal_frac=0.0,
        ph_qual=None,
        cc_flag=None,
        limit_nsigma=3.0,
    )
    phot = SourcePhotometry(source_id="desi:42", z=1.0, bands=(band,))
    positive = inject_photometry(phot, [-1.0]).bands[0]
    expected = BandMeasurement(**asdict(positive))
    assert asdict(positive) == asdict(expected)
    args = dict(
        kind="upper_limit",
        fnu=positive.fnu_jy,
        sigma_stat=positive.sigma_stat_jy,
        cal_frac=positive.cal_frac,
    )
    assert np.array_equal(
        neg2loglike_censored(
            np.array([0.0, 1.0]), nsigma=positive.limit_nsigma, **args
        ),
        neg2loglike_censored(
            np.array([0.0, 1.0]), nsigma=expected.limit_nsigma, **args
        ),
    )
    negative = inject_photometry(phot, [-4.0]).bands[0]
    assert negative.limit_nsigma == -1.0
    assert negative.fnu_jy == -3.5 and negative.kind == "upper_limit"
    value = neg2loglike_censored(
        1.0,
        kind="upper_limit",
        fnu=negative.fnu_jy,
        sigma_stat=negative.sigma_stat_jy,
        cal_frac=0.0,
        nsigma=negative.limit_nsigma,
    )
    assert value == -2.0 * log_ndtr(-2.0)


def test_host_table_cli(tmp_path):
    import pandas as pd

    from test_b_jobs import call, config_path, make_source_products

    cfg = config_path(tmp_path)
    paths, _ = make_source_products(tmp_path)
    checkpoint = tmp_path / "checkpoints"
    call(
        "hotdust_clock.robustness.jobs",
        [
            "host",
            "--photometry",
            paths["phot"],
            "--sources",
            paths["sources"],
            "--host-per-mass",
            paths["mass"],
            "--config",
            cfg,
            "--output",
            checkpoint,
            "--workers",
            1,
        ],
    )
    output = tmp_path / "out.parquet"
    result = call(
        "hotdust_clock.robustness.jobs",
        [
            "host-table",
            "--photometry",
            paths["phot"],
            "--sources",
            paths["sources"],
            "--host-per-mass",
            paths["mass"],
            "--config",
            cfg,
            "--checkpoints",
            checkpoint,
            "--output",
            output,
        ],
    )
    assert result["rows"] == 2
    assert len(host_refit_draws(pd.read_parquet(output), n_draws=1)[0]) == 2
