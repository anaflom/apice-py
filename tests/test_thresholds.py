"""Stored relative thresholds (apice.thresholds; architecture notes, section 4)."""

import warnings

import numpy as np
import pytest

from apice.artifacts_structure import ArtifactsRaw
from apice.steps import read_raw_apice, save_raw_apice
from conftest import attach_artifacts, quiet, reference_step
from synthetic import SyntheticEEG


def _raw(seed=4):
    s = SyntheticEEG(32, duration=30, seed=seed)
    s.add_motion("O1", onset=8.0, duration=1.2)
    s.add_glitch(["Fz"], onset=15.0, duration=0.05)
    s.add_motion("Cz", onset=22.0, duration=0.8)
    raw, _ = s.build()
    return raw


def _detected(art):
    return np.asarray(art.BCT, bool).copy()


def test_record_stores_limits_and_does_not_change_detection():
    raw = _raw()
    plain = ArtifactsRaw.from_raw(raw.copy())
    r1 = raw.copy()
    art = quiet(ArtifactsRaw.from_raw, r1)
    quiet(art.detect_artifacts, r1)                       # default: record
    assert art.thresholds
    for k, e in art.thresholds.items():
        assert e["rule"] in ("per_channel", "all")
        if e["rule"] == "per_channel":
            assert e["ch_names"] == r1.ch_names and len(e["t_u"]) == len(r1.ch_names)
        assert len(e["params_hash"]) == 12
    # identical to a detection without storing (threshold_mode None: the detectors alone)
    r = quiet(attach_artifacts, raw.copy())
    quiet(reference_step, r, "detect_artifacts")
    np.testing.assert_array_equal(_detected(art), np.asarray(r.artifacts.BCT, bool))
    assert art.history[-1]["cfg"]["thresholds"] == "record"


def test_reuse_applies_the_stored_limits():
    raw = _raw()
    art = quiet(ArtifactsRaw.from_raw, raw)
    quiet(art.detect_artifacts, raw)
    stored = {k: dict(v) for k, v in art.thresholds.items()}
    # smaller data (e.g. after correction): recomputed limits shrink, stored ones do not
    raw._data *= 0.5
    a_reuse = art.copy()
    a_reuse.BCT[:] = False
    a_recomp = a_reuse.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("error")                    # all limits found: no warning
        quiet(a_reuse.detect_artifacts, raw.copy(), thresholds="reuse")
    quiet(a_recomp.detect_artifacts, raw.copy(), thresholds="recompute")
    n_reuse, n_recomp = _detected(a_reuse).sum(), _detected(a_recomp).sum()
    assert n_reuse < n_recomp
    assert {k: v["t_u"] for k, v in a_reuse.thresholds.items()} == {k: v["t_u"] for k, v in stored.items()}
    assert any(a_recomp.thresholds[k]["t_u"] != stored[k]["t_u"] for k in stored)


def test_reuse_without_matching_entry_recomputes_with_warning():
    raw = _raw()
    art = quiet(ArtifactsRaw.from_raw, raw)
    with pytest.warns(UserWarning, match="no stored thresholds"):
        quiet(art.detect_artifacts, raw, thresholds="reuse")
    assert not art.thresholds                             # reuse never stores

    from apice.utils import get_cfg
    cfg = get_cfg(None, "detect_artifacts_motion_config.json")
    art2 = quiet(ArtifactsRaw.from_raw, raw)
    quiet(art2.detect_artifacts, raw, cfg=cfg)
    alg = cfg["artifacts_amplitude"]["algorithms"]
    p = alg[next(iter(alg))]["parameters"]               # relative (outliers_per_channel)
    assert p["thresh_type"] == "outliers_per_channel"
    p["thresh"] = [-9, 9]
    with pytest.warns(UserWarning, match="other detector parameters"):
        quiet(art2.detect_artifacts, raw, cfg=cfg, thresholds="reuse")


def test_reuse_new_channel_recomputed_with_warning():
    raw = _raw()
    art = quiet(ArtifactsRaw.from_raw, raw)
    quiet(art.detect_artifacts, raw)
    raw2 = raw.copy()
    raw2.add_reference_channels("REF")
    raw2._data[-1] = raw2._data[0] * 0.9
    with pytest.warns(UserWarning, match=r"channels \['REF'\]"):
        quiet(art.detect_artifacts, raw2, thresholds="reuse")


def test_thresholds_saved_in_the_sidecar(tmp_path):
    raw = _raw()
    art = quiet(ArtifactsRaw.from_raw, raw)
    quiet(art.detect_artifacts, raw)
    fname = tmp_path / "t_raw.fif"
    quiet(save_raw_apice, raw, art, fname)
    raw2, art2 = quiet(read_raw_apice, fname)
    assert art2.thresholds.keys() == art.thresholds.keys()
    for k in art.thresholds:
        np.testing.assert_array_equal(np.asarray(art2.thresholds[k]["t_l"], float),
                                      np.asarray(art.thresholds[k]["t_l"], float))
        np.testing.assert_array_equal(np.asarray(art2.thresholds[k]["t_u"], float),
                                      np.asarray(art.thresholds[k]["t_u"], float))
    # reuse after reloading
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        quiet(art2.detect_artifacts, raw2, thresholds="reuse")


def test_invalid_mode():
    raw = _raw()
    with pytest.raises(ValueError):
        ArtifactsRaw.from_raw(raw).detect_artifacts(raw, thresholds="freeze")


def test_pipeline_reuses_thresholds_after_correction(tmp_path):
    from apice.pipeline import preprocess_apice_default
    raw = _raw(seed=8)
    kw = dict(create_report=False, save_log=False, save_summary=False, save_cfg=False, save_data=False,
              save_report=False, n_jobs=1, output_dir=tmp_path, file_name="x")
    r1, a1, _, _ = quiet(preprocess_apice_default, raw.copy(), **kw)
    r2, a2, _, _ = quiet(preprocess_apice_default, raw.copy(), thresholds_after_correction="recompute", **kw)
    modes = [h["cfg"]["thresholds"] for h in a1.history if h["step"] == "detect_artifacts"]
    assert modes == ["record", "reuse"]
    assert [h["cfg"]["thresholds"] for h in a2.history if h["step"] == "detect_artifacts"] == ["record", "recompute"]
    # identical up to the detection after correction; there, reuse marks a subset of what recompute marks
    np.testing.assert_allclose(r1.get_data(), r2.get_data(), rtol=0, atol=0)
    b1, b2 = np.asarray(a1.BCT, bool), np.asarray(a2.BCT, bool)
    assert b1.sum() <= b2.sum()
    with pytest.raises(ValueError):
        preprocess_apice_default(raw.copy(), thresholds_after_correction="freeze", **kw)
