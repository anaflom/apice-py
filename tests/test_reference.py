"""Recorded reference channels (apice.reference): handled inside every step while they are flat."""

import contextlib
import io
import warnings

import mne
import numpy as np
import pytest

from apice import reference as _ref
from apice.artifacts_structure import ArtifactsEpochs, ArtifactsRaw
from apice.steps import read_epochs_apice, read_raw_apice, save_epochs_apice, save_raw_apice
from conftest import quiet
from synthetic import SyntheticEEG


def raw_with_reference(ref=("Cz",), flat_other=None, seed=4, duration=40):
    s = SyntheticEEG(32, duration=duration, seed=seed)
    if flat_other:
        s.add_flat(flat_other)
    raw, _ = s.build()
    raw.load_data()
    for ch in ref:
        raw._data[raw.ch_names.index(ch)] = 0.0     # recorded reference: zero in its own reference
    return raw


def bc_names(art):
    return [c for c, b in zip(art.ch_names, np.asarray(art.BC).reshape(-1, len(art.ch_names)).any(0)) if b]


# ---------------------------------------------------------------- detection
def test_flat_reference_never_bad_but_flat_channel_is():
    raw = raw_with_reference(flat_other="F3")
    art = quiet(ArtifactsRaw.from_raw, raw, reference_channels="Cz")
    assert _ref.active(art) == ["Cz"]
    quiet(art.detect_bad_channels, raw)
    assert "F3" in bc_names(art) and "Cz" not in bc_names(art)
    assert "Cz" not in raw.info["bads"]
    i = raw.ch_names.index("Cz")
    np.testing.assert_array_equal(np.asarray(art.BCT)[i], np.asarray(art.BT).ravel())


def test_without_declaring_the_flat_reference_is_bad_and_noted():
    raw = raw_with_reference()
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        art = ArtifactsRaw.from_raw(raw)
        art.detect_bad_channels(raw)
    assert "Cz" in bc_names(art)
    assert "are zero everywhere" in out.getvalue()


def test_reference_not_counted_in_bad_times():
    """2 of 9 non-reference channels bad (22 %) is below thresh_bad_times=0.3; counting a
    (marked) reference would make it 3 of 10 (30 %)."""
    raw = mne.io.RawArray(np.random.default_rng(0).normal(0, 1e-5, (10, 2000)),
                          mne.create_info([f"E{i}" for i in range(10)], 250.0, "eeg"), verbose=False)
    raw._data[9] = 0
    art = quiet(ArtifactsRaw.from_raw, raw, reference_channels=["E9"], thresh_bad_times=0.29)
    art.BCT[[0, 1, 9], 500:700] = True
    quiet(art.define_bcbt)
    assert not np.asarray(art.BT).any()
    assert not np.asarray(art.BC)[9].any()
    art.reference_channels = []
    art.ref_mask[:] = False
    art.BCT[9, 500:700] = True
    quiet(art.define_bcbt)
    assert np.asarray(art.BT)[0, 500:700].all()      # with the reference counted: bad time


def test_relative_thresholds_ignore_reference():
    raw = raw_with_reference()
    art = quiet(ArtifactsRaw.from_raw, raw, reference_channels="Cz")
    data = np.ones((1, len(raw.ch_names), 10))
    _ref.exclude_from_stats(art, data)
    assert np.isnan(data[0, raw.ch_names.index("Cz")]).all() and np.isfinite(np.delete(data, raw.ch_names.index("Cz"), 1)).all()


# ---------------------------------------------------------------- manual / re-referencing
def test_manual_bad_mark_on_flat_reference_is_ignored():
    raw = raw_with_reference()
    raw.info["bads"] = ["Cz"]
    art = quiet(ArtifactsRaw.from_raw, raw, reference_channels="Cz")
    with pytest.warns(UserWarning, match="marked bad manually"):
        quiet(art.define_bcbt)
    assert "Cz" not in bc_names(art)


def test_rereferenced_reference_is_a_normal_channel():
    raw = raw_with_reference()
    art = quiet(ArtifactsRaw.from_raw, raw, reference_channels="Cz")
    raw.set_eeg_reference("average", verbose=False)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        art.detect_bad_channels(raw)
    assert _ref.active(art) == [] and "no longer flat" in out.getvalue()


# ---------------------------------------------------------------- epochs, sidecar, segmentation
def test_epochs_reference_bct_equals_bad_times():
    raw = raw_with_reference()
    ep = mne.make_fixed_length_epochs(raw, duration=2.0, preload=True, verbose=False)
    art = quiet(ArtifactsEpochs.from_epochs, ep, reference_channels="Cz")
    i = ep.ch_names.index("Cz")
    art.BCT[:, i, :] = True
    art.BCT[1, :20, 50:80] = True       # most channels -> bad time in epoch 1
    quiet(art.define_bcbt)
    np.testing.assert_array_equal(art.BCT[:, i, :], np.asarray(art.BT)[:, 0, :])
    assert not np.asarray(art.BC)[:, i].any()
    assert np.asarray(art.BT)[1, 0, 50:80].all()


def test_reference_saved_and_passed_to_epochs(tmp_path):
    raw = raw_with_reference()
    art = quiet(ArtifactsRaw.from_raw, raw, reference_channels=["Cz"])
    quiet(save_raw_apice, raw, art, tmp_path / "x-preproc-raw.fif")
    raw2, art2 = quiet(read_raw_apice, tmp_path / "x-preproc-raw.fif")
    assert art2.reference_channels == ["Cz"] and _ref.active(art2) == ["Cz"]
    events = mne.make_fixed_length_events(raw2, id=1, start=1.0, duration=2.0)
    ep, eart = quiet(art2.segment, raw2, events, {"a": 1}, tmin=-0.2, tmax=0.8, baseline=None, verbose="ERROR")
    assert eart.reference_channels == ["Cz"] and _ref.active(eart) == ["Cz"]
    quiet(save_epochs_apice, ep, eart, tmp_path / "x-epo.fif")
    _, eart2 = quiet(read_epochs_apice, tmp_path / "x-epo.fif")
    assert eart2.reference_channels == ["Cz"]


# ---------------------------------------------------------------- pipeline and ICA
def test_pipeline_never_interpolates_the_reference(tmp_path):
    from apice.pipeline import preprocess_apice_default
    raw = raw_with_reference(flat_other="F3", duration=60)
    raw.set_annotations(None)
    r, art, _, _ = quiet(preprocess_apice_default, raw, output_dir=tmp_path, file_name="ref", create_report=False,
                         save_log=False, save_data=False, save_summary=False, save_cfg=False, save_report=False,
                         n_jobs=1, reference_channels=["Cz"])
    i = r.ch_names.index("Cz")
    assert np.all(r.get_data(picks=[i]) == 0)                  # still the flat reference
    assert all("Cz" not in (h.get("stats") or {}).get("bad_channels_after", []) for h in art.history)
    assert not any("Cz" in (h["stats"].get("channels_interpolated") or []) for h in art.history if h.get("stats"))
    assert "F3" in bc_names(art) or any("F3" in (h["stats"].get("channels_interpolated") or [])
                                        for h in art.history if h.get("stats"))
    assert not any(h["step"] == "deal_with_reference_channels" for h in art.history)


@pytest.mark.parametrize("avg_ref", [False, True])
def test_ica_handles_flat_reference(tmp_path, avg_ref):
    pytest.importorskip("sklearn")
    pytest.importorskip("onnxruntime")          # ICLabel backend (the [ica] extra)
    from apice.ica import clean_ica
    raw = raw_with_reference(duration=60)
    raw.set_annotations(None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            clean, ica, _ = clean_ica(raw.copy(), reference_channels=["Cz"], method="fastica", fit_params=None,
                                      n_components=10, label_components_method="iclabel",
                                      iclabel_set_average_reference=avg_ref,
                                      create_report=False, save_ica=False, save_cfg=False)
    assert ("Cz" in ica.ch_names) == avg_ref
    assert np.all(clean.get_data(picks=["Cz"]) == 0) or np.abs(clean.get_data(picks=["Cz"])).max() < 1e-12
