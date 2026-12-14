import numpy as np
import pandas as pd
import pytest

from hotdust_clock.derived import DerivedDir, ManifestError, Number


def test_round_trip_and_manifest(tmp_path):
    d = DerivedDir(tmp_path)
    frame = pd.DataFrame({"source_id": ["sdss:1-2-3", "desi:4"], "z": [1.0, 1.2]})
    d.write_table("sources.parquet", frame)
    d.write_json("sample/counts.json", {"n": np.int64(3), "x": np.float64(0.5)})
    d.write_arrays("oii/arr.npz", a=np.arange(3.0))
    d.write_manifest({"code": "test"})

    manifest = d.verify()
    assert set(manifest["files"]) == {
        "sources.parquet",
        "sample/counts.json",
        "oii/arr.npz",
    }
    pd.testing.assert_frame_equal(d.table("sources.parquet"), frame)
    assert d.json("sample/counts.json") == {"n": 3, "x": 0.5}
    assert np.array_equal(d.arrays("oii/arr.npz")["a"], np.arange(3.0))


def test_verify_rejects_changed_missing_and_unlisted_files(tmp_path):
    d = DerivedDir(tmp_path)
    d.write_json("a.json", {"v": 1})
    d.write_manifest({})
    d.write_json("a.json", {"v": 2})
    with pytest.raises(ManifestError, match="checksum"):
        d.verify()
    d.write_manifest({})
    d.write_json("b.json", {})
    with pytest.raises(ManifestError, match="not in the manifest"):
        d.verify()
    d.path("b.json").unlink()
    d.path("a.json").unlink()
    with pytest.raises(ManifestError, match="missing"):
        d.verify()


def test_json_refuses_nan_and_paths_outside_root(tmp_path):
    d = DerivedDir(tmp_path)
    with pytest.raises(ValueError):
        d.write_json("x.json", {"v": float("nan")})
    with pytest.raises(ValueError, match="outside"):
        d.path("../x.json")


def test_number_record():
    n = Number("oii.n_final", 25886, "25,886", "sample.cutflow.counts")
    assert n.as_dict()["value"] == 25886


def test_export_keeps_records_of_steps_not_rerun(tmp_path, monkeypatch):
    import sys
    import types

    from hotdust_clock import export

    calls = []

    def make(name):
        def step(inputs, out, cfg):
            calls.append(name)
            out.write_json(f"{name}/value.json", {"v": inputs.get("v")})
            return {"inputs": {"v": inputs.get("v")}}

        return step

    module = types.ModuleType("fake_steps")
    module.a, module.b = make("a"), make("b")
    monkeypatch.setitem(sys.modules, "fake_steps", module)
    monkeypatch.setattr(export, "STEPS", {"a": "fake_steps:a", "b": "fake_steps:b"})
    inputs = tmp_path / "inputs.yaml"
    inputs.write_text("a: {v: 1}\nb: {v: 2}\n")
    config = tmp_path / "paper.yaml"
    config.write_text("x: 1\n")
    out = tmp_path / "derived"

    export.run(inputs, config, out, [])
    inputs.write_text("a: {v: 3}\nb: {v: 2}\n")
    export.run(inputs, config, out, ["a"])

    assert calls == ["a", "b", "a"]
    manifest = DerivedDir(out).verify()
    steps = manifest["provenance"]["steps"]
    assert steps["a"]["record"] == {"inputs": {"v": 3}}
    assert steps["b"]["record"] == {"inputs": {"v": 2}}
    assert DerivedDir(out).json("a/value.json") == {"v": 3}
