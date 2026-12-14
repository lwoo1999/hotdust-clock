import json

import numpy as np
import pandas as pd
import pytest

from hotdust_clock.config import Config, load_paper_config
from hotdust_clock.derived import DerivedDir
from hotdust_clock.robustness import derived as rd

CFG = load_paper_config()


def _unit(directory, sid, log_cf, log_cf_alt, status="ok"):
    result = {
        "baseline": {"log_cf": log_cf, "objective": 10.0},
        "best": {
            "log_cf_cat3d_nobb": log_cf_alt,
            "incl_deg": 30.0,
            "objective": 9.0,
        },
    }
    rec = {
        "key": f"cat3d:{sid}",
        "status": status,
        "result": result,
        "result_hash": sid,
    }
    (directory / f"{abs(hash(sid))}.json").write_text(json.dumps(rec))


def _setup(tmp_path, n=5):
    ck = tmp_path / "ck"
    ck.mkdir(parents=True)
    sids = [f"sdss:1-2-{i}" for i in range(n)]
    cf = np.linspace(-0.8, -0.2, n)
    for s, c in zip(sids, cf, strict=True):
        _unit(ck, s, float(c), float(c) + 0.04)
    (ck / "worker_affinity.json").write_text("[]")
    d = DerivedDir(tmp_path / "derived")
    src = pd.DataFrame(
        {
            "source_id": sids + ["desi:9"],
            "log_cf": [*cf, 0.0],
            "oii_bin": [0] * n + [-1],
        }
    )
    d.write_table("sources.parquet", src)
    return ck, d


def test_export_and_numbers_on_synthetic_refits(tmp_path):
    ck, d = _setup(tmp_path)
    inputs = Config({"cat3d_results": str(ck)}, "test")
    rec = rd.export(inputs, d, CFG)
    assert rec["inputs"]["cat3d_results"]["units"] == 5
    nums = {n.key: n.value for n in rd.numbers(d, CFG)}
    assert nums["robustness.cat3d_n"] == 5
    assert nums["robustness.cat3d_median_offset"] == pytest.approx(0.04)
    assert nums["robustness.cat3d_frac_within"] == 1.0


def test_export_refuses_incomplete_or_failed_refits(tmp_path):
    ck, _ = _setup(tmp_path)
    _unit(ck, "sdss:1-2-0", -0.8, 0.0, status="error")
    with pytest.raises(ValueError, match="failed"):
        rd.read_cat3d_checkpoints(ck)
    ck2, d2 = _setup(tmp_path / "b", n=3)
    d2.write_table(
        "sources.parquet",
        pd.DataFrame({"source_id": ["sdss:x"], "log_cf": [0.0], "oii_bin": [0]}),
    )
    inputs2 = Config({"cat3d_results": str(ck2)}, "test")
    with pytest.raises(ValueError, match="cover"):
        rd.export(inputs2, d2, CFG)


def test_inclination_half_widths_round_to_the_printed_values():
    nums = {n.key: n for n in rd.numbers_inclination(CFG)}
    for theta, printed in ((30, 0.035), (45, 0.083), (60, 0.16)):
        n = nums[f"robustness.inclination_half_width_{theta}deg"]
        digits = len(n.printed.split(".")[1])
        assert round(n.value, digits) == printed
