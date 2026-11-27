"""Architecture step 1: plain MNE Raw + ArtifactsRaw (apice.artifacts_sync, apice.steps).

Covers realignment after MNE operations, export to info['bads'] / BAD_apice
annotations, the check of what the user changed among APICE's marks, the
explicit incorporation of other annotations, the sidecar file and the
prototype detection step.
"""

import datetime as dt
import warnings

import mne
import numpy as np
import pytest

from apice import RawAPICE
from apice import artifacts_sync as S
from apice.steps import detect_artifacts, prepare, read_raw_apice, save_raw_apice
from conftest import quiet
from synthetic import SyntheticEEG

SF = 250.0


def _raw(first_samp=0, meas_date=True, n_ch=8, dur=20.0, seed=0):
    rng = np.random.default_rng(seed)
    info = mne.create_info([f"E{i}" for i in range(n_ch)], SF, "eeg")
    raw = mne.io.RawArray(rng.normal(0, 1e-5, (n_ch, int(dur * SF))), info, first_samp=first_samp,
                          verbose="ERROR")
    raw.set_meas_date(dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc) if meas_date else None)
    return raw


def _art(raw):
    """Artifacts with a manual bad channel (E7, not implied by BCT), BCT on one
    channel and bad times over all channels at 4-4.4 s and 10-10.2 s."""
    art = quiet(S.from_mne, raw)
    art.BCT[2, 100:200] = True
    art.BCT[:, 1000:1100] = True
    art.BCT[:, 2500:2550] = True
    art.CCT[3, 300:320] = True
    art.BCmanual[7] = True
    quiet(art.define_bcbt)
    return art


def _bad_samples_by_mne(raw):
    """Samples MNE skips with reject_by_annotation."""
    d = raw.get_data(picks=[0], reject_by_annotation="NaN", verbose="ERROR")[0]
    return np.isnan(d)


def _add_annotation(raw, start, stop, desc, ch_names=()):
    """Add an annotation over samples [start, stop) with MNE's own conventions."""
    onset = raw.first_time + start / SF if raw.info["meas_date"] is not None else start / SF
    raw.annotations.append(onset, (stop - start) / SF, desc, ch_names=[tuple(ch_names)])


def _apice_idx(raw):
    return [i for i, d in enumerate(raw.annotations.description) if d == S.APICE_DESCRIPTION]


# ------------------------------------------------------------------- export
@pytest.mark.parametrize("first_samp", [0, 777])
@pytest.mark.parametrize("meas_date", [True, False])
def test_export_matches_what_mne_rejects(first_samp, meas_date):
    raw = _raw(first_samp, meas_date)
    art = _art(raw)
    art.export_to(raw)
    assert raw.info["bads"] == ["E7"]
    bt = np.asarray(art.BT, bool).ravel()
    assert bt[1000:1100].all() and bt[2500:2550].all()
    np.testing.assert_array_equal(_bad_samples_by_mne(raw), bt)
    a = raw.annotations
    assert set(a.description) == {S.APICE_DESCRIPTION}
    assert all(e.get("apice") for e in a.extras)
    # epochs overlapping the bad times are rejected by plain MNE
    ev = np.array([[first_samp + 1020, 0, 1], [first_samp + 4000, 0, 1]])
    ep = mne.Epochs(raw, ev, tmin=0, tmax=0.2, baseline=None, verbose="ERROR", preload=True)
    assert len(ep) == 1


def test_export_keeps_other_annotations_and_replaces_its_own():
    raw = _raw()
    _add_annotation(raw, 50, 60, "stimulus")
    art = _art(raw)
    art.export_to(raw)
    art.export_to(raw)  # twice: no duplicates
    d = list(raw.annotations.description)
    assert d.count("stimulus") == 1
    assert d.count(S.APICE_DESCRIPTION) == 2


# ----------------------------------------- 2. changes to APICE's own marks
def test_deleted_or_shortened_apice_marks_become_good():
    raw = _raw()
    art = _art(raw)
    art.export_to(raw)
    i1, i2 = _apice_idx(raw)                     # 1000-1100, 2500-2550
    onset, dur = raw.annotations.onset[i1], raw.annotations.duration[i1]
    raw.annotations.delete([i1, i2])
    raw.annotations.append(onset if raw.info["meas_date"] is not None else onset - raw.first_time,
                           dur / 2, S.APICE_DESCRIPTION, extras=[{"apice": True}])   # 1000-1050 kept
    assert quiet(art.sync_from, raw)
    assert art.BTgood[1050:1100].all() and art.BTgood[2500:2550].all() and art.BTgood.sum() == 100
    quiet(art.define_bcbt)
    bt = np.asarray(art.BT, bool).ravel()
    assert bt[1000:1050].all() and not bt[1050:1100].any() and not bt[2500:2550].any()
    assert np.asarray(art.BCT, bool)[:, 2500:2550].all()      # the detectors' marks are kept
    art.export_to(raw)                                         # not brought back
    np.testing.assert_array_equal(_bad_samples_by_mne(raw), bt)
    assert quiet(art.sync_from, raw) == []


def test_bad_channel_edits():
    raw = _raw()
    art = _art(raw)
    art.BCT[5, :] = True                       # E5 bad by derivation
    quiet(art.define_bcbt)
    art.export_to(raw)
    assert raw.info["bads"] == ["E5", "E7"]
    raw.info["bads"] = ["E1"]                  # E5, E7 removed; E1 added
    quiet(art.sync_from, raw)
    assert art.BCgood.tolist() == [False] * 5 + [True, False, False]   # E5 derived -> good
    assert art.BCmanual.tolist() == [False, True] + [False] * 6        # E7 was manual -> removed
    quiet(art.define_bcbt)
    assert np.asarray(art.BC, bool).ravel().tolist() == [False, True] + [False] * 6
    assert np.asarray(art.BCT, bool)[5].all()


def test_other_annotations_are_not_read_by_sync():
    raw = _raw()
    art = _art(raw)
    art.export_to(raw)
    _add_annotation(raw, 4000, 4100, "BAD_")
    assert quiet(art.sync_from, raw) == []
    assert not np.asarray(art.BCT, bool)[:, 4000:4100].any()
    assert S.unread_bad_annotations(raw) == ["BAD_"]


# --------------------------------------------- 1. incorporating annotations
@pytest.mark.parametrize("remove", [False, True])
def test_incorporate_annotations_by_pattern(remove):
    raw = _raw()
    art = _art(raw)
    art.export_to(raw)
    _add_annotation(raw, 4000, 4100, "my_bad")                        # whole channel
    _add_annotation(raw, 3000, 3050, "my_bad_ch", ch_names=["E4"])     # one channel
    _add_annotation(raw, 4500, 4520, "BAD_muscle")                     # not matching
    _add_annotation(raw, 50, 60, "stimulus")
    n = quiet(art.incorporate_annotations, raw, "MY_BAD*", source="rater1", remove=remove)
    assert n == 2
    bct = np.asarray(art.BCT, bool)
    assert bct[:, 4000:4100].all() and bct[4, 3000:3050].all() and not bct[3, 3000:3050].any()
    assert not bct[:, 4500:4520].any()
    assert art.incorporated["rater1"].sum() == 8 * 100 + 50
    left = list(raw.annotations.description)
    assert ("my_bad" in left) == (not remove) and ("my_bad_ch" in left) == (not remove)
    assert "BAD_muscle" in left and "stimulus" in left
    quiet(art.define_bcbt)
    bt = np.asarray(art.BT, bool).ravel()
    assert bt[4000:4100].all()                                         # all channels -> bad time
    art.export_to(raw)
    assert S.apice_marks(raw)[4000:4100].all()                         # exported by APICE
    assert quiet(art.sync_from, raw) == []


def test_incorporating_twice_is_harmless_and_never_matches_apice_marks():
    raw = _raw()
    art = _art(raw)
    art.export_to(raw)
    _add_annotation(raw, 4000, 4100, "BAD_manual")
    quiet(art.incorporate_annotations, raw, "bad*")
    bct = np.asarray(art.BCT, bool).copy()
    assert quiet(art.incorporate_annotations, raw, "bad*") == 1        # only BAD_manual, not BAD_apice
    np.testing.assert_array_equal(np.asarray(art.BCT, bool), bct)


# ------------------------------------------------------------------ sidecar
@pytest.mark.parametrize("first_samp", [0, 1234])
def test_sidecar_roundtrip_keeps_masks_and_layers(tmp_path, first_samp):
    raw = _raw(first_samp)
    art = _art(raw)
    art.export_to(raw)
    _add_annotation(raw, 4000, 4100, "my_bad")
    quiet(art.incorporate_annotations, raw, "my_bad", remove=True)
    raw.annotations.delete(_apice_idx(raw)[1])                          # 2500-2550 -> good
    quiet(art.sync_from, raw)
    quiet(art.define_bcbt)
    fname = tmp_path / "x_raw.fif"
    quiet(save_raw_apice, raw, art, fname)
    assert S.sidecar_path(fname).name == "x_raw-apice.npz"
    raw2, art2 = quiet(read_raw_apice, fname)
    for k in ("BCT", "CCT", "BC", "BT", "BCmanual", "BCgood", "BTgood"):
        np.testing.assert_array_equal(np.asarray(getattr(art2, k), bool), np.asarray(getattr(art, k), bool),
                                      err_msg=k)
    np.testing.assert_array_equal(art2.incorporated["manual"], art.incorporated["manual"])
    assert art2.params == art.params
    # bad channel not implied by BCT survives the round trip and re-derivation
    quiet(art2.define_bcbt)
    assert np.asarray(art2.BC, bool)[7, 0]
    np.testing.assert_array_equal(np.asarray(art2.BT, bool), np.asarray(art.BT, bool))
    assert quiet(art2.sync_from, raw2) == []


def test_missing_sidecar_warns_and_keeps_bad_times(tmp_path):
    raw = _raw()
    art = _art(raw)
    fname = tmp_path / "x_raw.fif"
    quiet(save_raw_apice, raw, art, fname)
    S.sidecar_path(fname).unlink()
    with pytest.warns(UserWarning, match="no APICE sidecar"):
        raw2, art2 = quiet(read_raw_apice, fname)
    quiet(art2.define_bcbt)
    np.testing.assert_array_equal(np.asarray(art2.BT, bool), np.asarray(art.BT, bool))
    assert np.asarray(art2.BC, bool)[7, 0]
    assert not np.asarray(art2.BCT, bool)[2, 100:200].any()            # channel-level marks lost


def test_recording_not_processed_needs_no_sidecar(tmp_path):
    raw = _raw()
    _add_annotation(raw, 50, 60, "stimulus")
    raw.info["bads"] = ["E3"]
    fname = tmp_path / "new_raw.fif"
    raw.save(fname, verbose="ERROR")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        raw2, art2 = quiet(read_raw_apice, fname)
    assert art2.BCmanual.tolist() == [False] * 3 + [True] + [False] * 4


def test_legacy_rawapice_export_is_converted(tmp_path):
    s = SyntheticEEG(32, duration=10, seed=2)
    s.add_motion("Cz", onset=3.0, duration=1.0)
    raw, truth = s.build()
    r = quiet(RawAPICE, raw)
    r.artifacts.BCT[:] = truth.mask
    quiet(r.define_bcbt)
    fname = tmp_path / "legacy_raw.fif"
    quiet(r.export, fname)
    raw2, art2 = quiet(read_raw_apice, fname)
    np.testing.assert_array_equal(np.asarray(art2.BCT, bool), truth.mask)
    assert not any(d in S.LEGACY_LABELS.values() for d in raw2.annotations.description)


# ---------------------------------------------------------------- alignment
def _check_shifted(art, art0, picks, start, n):
    np.testing.assert_array_equal(np.asarray(art.BCT, bool),
                                  np.asarray(art0.BCT, bool)[picks][:, start:start + n])
    np.testing.assert_array_equal(np.asarray(art.BT, bool).ravel(),
                                  np.asarray(art0.BT, bool).ravel()[start:start + n])
    np.testing.assert_array_equal(np.asarray(art.BC, bool).ravel(),
                                  np.asarray(art0.BC, bool).ravel()[picks])


@pytest.mark.parametrize("first_samp", [0, 500])
def test_align_after_crop_pick_reorder_drop(first_samp):
    raw = _raw(first_samp)
    art = _art(raw)
    art.export_to(raw)
    art0 = art.copy()
    raw.crop(tmin=2.0, tmax=15.0)
    raw.reorder_channels(["E7", "E2", "E0", "E4"] + ["E1", "E3", "E5", "E6"])
    raw.drop_channels(["E1", "E5"])
    changes = quiet(art.align_to, raw)
    assert any("cropped" in c for c in changes) and any("removed" in c for c in changes)
    picks = [7, 2, 0, 4, 3, 6]
    _check_shifted(art, art0, picks, 500, raw.n_times)
    assert art.ch_names == raw.ch_names
    assert quiet(art.sync_from, raw) == []      # cropped annotations still match the snapshot


def test_align_added_channel_is_good():
    raw = _raw()
    art = _art(raw)
    raw.add_reference_channels("REF")
    quiet(art.align_to, raw)
    assert art.ch_names[-1] == "REF"
    assert not np.asarray(art.BCT, bool)[-1].any() and not np.asarray(art.BC, bool)[-1, 0]


def test_align_after_resample_keeps_short_marks():
    raw = _raw()
    art = _art(raw)
    art.BCT[1, 3333] = True                     # single sample
    raw.resample(100.0, verbose="ERROR")
    quiet(art.align_to, raw)
    assert art.sfreq == 100.0 and np.asarray(art.BCT).shape == (8, raw.n_times)
    bct = np.asarray(art.BCT, bool)
    assert bct[1, int(3333 * 100 / SF)]          # not lost when downsampling
    assert bct[2, 40:80].all()                   # 100-200 at 250 Hz


def test_align_errors_when_not_possible():
    raw = _raw()
    art = _art(raw)
    renamed = raw.copy().rename_channels({"E3": "X3"})
    with pytest.raises(S.AlignmentError, match="renamed"):
        art.copy().align_to(renamed)
    longer = mne.concatenate_raws([raw.copy(), raw.copy()], verbose="ERROR")
    with pytest.raises(S.AlignmentError, match="cannot be realigned"):
        art.copy().align_to(longer)


# --------------------------------------------------------------- the step
def test_detect_artifacts_on_plain_mne_matches_rawapice():
    s = SyntheticEEG(32, duration=30, seed=5)
    s.add_motion("Cz", onset=8.0, duration=1.5)
    s.add_glitch(["Fz"], onset=20.0, duration=0.05)
    raw, truth = s.build()
    r = quiet(RawAPICE, raw.copy())
    quiet(r.detect_artifacts)
    raw2, art = quiet(detect_artifacts, raw.copy())
    assert not hasattr(raw2, "artifacts")
    assert isinstance(raw2, mne.io.BaseRaw) and not isinstance(raw2, RawAPICE)
    np.testing.assert_array_equal(np.asarray(art.BCT, bool), np.asarray(r.artifacts.BCT, bool))
    np.testing.assert_array_equal(np.asarray(art.BT, bool), np.asarray(r.artifacts.BT, bool))
    # data untouched (up to rounding: some detectors subtract and add back, as in RawAPICE)
    np.testing.assert_allclose(raw2.get_data(), raw.get_data(), rtol=0, atol=1e-18)
    np.testing.assert_array_equal(_bad_samples_by_mne(raw2), np.asarray(art.BT, bool).ravel())


def test_detect_artifacts_keeps_user_changes_between_steps():
    s = SyntheticEEG(32, duration=30, seed=6)
    s.add_motion("Cz", onset=8.0, duration=1.5)
    s.add_glitch(list(range(32)), onset=15.0, duration=0.2)    # all channels -> bad time
    raw, _ = s.build()
    raw, art = quiet(detect_artifacts, raw)
    derived = _apice_idx(raw)
    assert derived
    raw.annotations.delete(derived)              # the user rejects all APICE bad times
    _add_annotation(raw, 5000, 5250, "rater_bad")  # and marks another segment
    raw.crop(tmin=1.0)                           # and crops with MNE
    raw, art = quiet(detect_artifacts, raw, art, incorporate=dict(pattern="rater_bad", remove=True))
    bt = np.asarray(art.BT, bool).ravel()
    assert bt[5000 - 250:5250 - 250].all()
    assert "rater_bad" not in raw.annotations.description
    marks = S.apice_marks(raw)
    assert marks[5000 - 250:5250 - 250].all() and marks.sum() == 250
    assert art.BTgood.any()


def test_prepare_refuses_rawapice():
    s = SyntheticEEG(32, duration=5, seed=1)
    raw, _ = s.build()
    r = quiet(RawAPICE, raw)
    with pytest.raises(TypeError):
        prepare(r)


# ----------------------------------------------- all raw steps (step 3a)
def _cfgs():
    from apice.standard_conf import cfg_correction_spline_segments
    from apice.utils import get_cfg
    seg = cfg_correction_spline_segments(parallelize_mode="channels")
    seg["n_jobs"] = 1
    ch = get_cfg(None, "correction_spline_channels_config.json")
    ch["n_jobs"] = 1
    return seg, ch


def test_raw_steps_on_plain_mne_match_rawapice(tmp_path):
    from apice import steps
    s = SyntheticEEG(32, duration=30, seed=7)
    s.add_flat("T8")
    s.add_glitch(["Fz", "F4"], onset=6.0, duration=0.05)
    s.add_motion("O1", onset=12.0, duration=1.2)
    s.add_motion("Cz", onset=20.0, duration=0.6)
    raw, _ = s.build()
    seg, ch = _cfgs()

    r = quiet(RawAPICE, raw.copy())
    for f, kw in [(r.detect_bad_channels, {}), (r.detect_glitches, {}), (r.correct_target_pca, {}),
                  (r.detect_artifacts, {}), (r.correct_spline_segments, dict(cfg=seg)),
                  (r.correct_spline_channels, dict(cfg=ch))]:
        quiet(f, **kw)

    p, art = raw.copy(), None
    for f, kw in [(steps.detect_bad_channels, {}), (steps.detect_glitches, {}),
                  (steps.correct_target_pca, {}), (steps.detect_artifacts, {}),
                  (steps.correct_spline_segments, dict(cfg=seg)),
                  (steps.correct_spline_channels, dict(cfg=ch))]:
        p, art = quiet(f, p, art, **kw)

    assert not hasattr(p, "artifacts")
    np.testing.assert_allclose(p.get_data(), r.get_data(), rtol=0, atol=1e-18)
    for k in ("BCT", "BC", "BT", "CCT"):
        np.testing.assert_array_equal(np.asarray(getattr(art, k), bool),
                                      np.asarray(getattr(r.artifacts, k), bool), err_msg=k)
    assert np.asarray(art.CCT, bool).any()                      # something was corrected
    assert [h["step"] for h in art.history] == [
        "detect_bad_channels", "detect_glitches", "correct_target_pca", "detect_artifacts",
        "correct_spline_segments", "correct_spline_channels"]
    fname = tmp_path / "steps_raw.fif"
    quiet(save_raw_apice, p, art, fname)
    _, art2 = quiet(read_raw_apice, fname)
    assert [h["step"] for h in art2.history] == [h["step"] for h in art.history]
    assert art2.history[3]["cfg"]["cfg"] == art.history[3]["cfg"]["cfg"]
