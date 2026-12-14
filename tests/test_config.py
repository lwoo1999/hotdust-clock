import pytest

from hotdust_clock.config import ConfigError, load_config, load_paper_config


def test_paper_config_values():
    cfg = load_paper_config()
    assert cfg.get("sample.log_lbol_min") == 46.0
    assert cfg.interval("sample.z_oii") == (0.8, 1.3)
    assert cfg.interval("sample.z_fir") == (0.36, 2.0)
    assert cfg.get("bins.oii") == 10
    assert cfg.get("bins.fir") == 8
    assert cfg.get("fir.estimator") == "B"
    assert cfg.cosmology("cosmology.sed").name == "Planck15"
    assert cfg.cosmology("cosmology.mbb").name == "Planck18"


def test_missing_key_raises():
    cfg = load_paper_config()
    with pytest.raises(ConfigError):
        cfg.get("sample.no_such_key")


def test_config_is_read_only():
    cfg = load_paper_config()
    with pytest.raises(TypeError):
        cfg.data["sample"]["av_max"] = 1.0


def test_unknown_cosmology_rejected(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("cosmology: {sed: WMAP9}\n")
    with pytest.raises(ConfigError):
        load_config(p).cosmology("cosmology.sed")
