"""Recording boundaries (apice.boundaries): normalisation to MNE's pair and segments."""

import contextlib
import io
from datetime import datetime, timezone

import numpy as np
import pytest
import mne
from mne.annotations import _annotations_starts_stops

from apice.boundaries import (BOUNDARY_PATTERNS, SEGMENT_SKIP, get_boundaries, get_segments,
                              normalize_boundaries)

SF = 250.0


def _raw(n=2500, first_samp=0, meas_date=None, seed=0, offset=0.0):
    rng = np.random.default_rng(seed)
    info = mne.create_info(["A", "B", "C"], SF, "eeg")
    raw = mne.io.RawArray(rng.standard_normal((3, n)) * 1e-6 + offset, info,
                          first_samp=first_samp, verbose="ERROR")
    if meas_date is not None:
        raw.set_meas_date(meas_date)
    return raw


def _add(raw, onsets_s, descs, durations=None):
    """Add annotations given in seconds from the first data sample."""
    durations = [0.0] * len(onsets_s) if durations is None else durations
    onset = np.asarray(onsets_s, float)
    if raw.info["meas_date"] is not None:   # absolute frame: include first_time
        onset = onset + raw.first_time
    raw.set_annotations(raw.annotations + mne.Annotations(
        onset, durations, descs, orig_time=raw.info["meas_date"]))
    return raw


def _mne_segments(raw):
    """Segments as MNE's filter computes them (private helper, test reference)."""
    on, off = _annotations_starts_stops(raw, list(SEGMENT_SKIP), invert=True)
    return np.array([(a, b) for a, b in zip(on, off) if b > a], int).reshape(-1, 2)


def _descs(raw):
    return [str(d) for d in raw.annotations.description]


FRAMES = [(0, None), (1000, None), (0, datetime(2020, 1, 1, tzinfo=timezone.utc)),
          (1000, datetime(2020, 1, 1, tzinfo=timezone.utc))]


def test_no_annotations_single_segment():
    raw = _raw()
    assert normalize_boundaries(raw, verbose=False).size == 0
    np.testing.assert_array_equal(get_segments(raw), [[0, raw.n_times]])
    assert len(raw.annotations) == 0


@pytest.mark.parametrize("first_samp,meas_date", FRAMES)
def test_eeglab_boundary_gets_mne_pair(first_samp, meas_date):
    raw = _add(_raw(first_samp=first_samp, meas_date=meas_date), [4.0], ["boundary"])
    b = normalize_boundaries(raw, verbose=False)
    np.testing.assert_array_equal(b, [1000])
    assert sorted(_descs(raw)) == ["BAD boundary", "EDGE boundary", "boundary"]
    np.testing.assert_array_equal(get_segments(raw), [[0, 1000], [1000, raw.n_times]])
    np.testing.assert_array_equal(get_segments(raw), _mne_segments(raw))
    # idempotent
    normalize_boundaries(raw, verbose=False)
    assert len(raw.annotations) == 3


def test_concatenate_raws_already_normalized():
    raw = mne.concatenate_raws([_raw(seed=i) for i in range(3)], verbose="ERROR")
    n_ann = len(raw.annotations)
    b = normalize_boundaries(raw, verbose=False)
    np.testing.assert_array_equal(b, [2500, 5000])
    assert len(raw.annotations) == n_ann
    np.testing.assert_array_equal(get_segments(raw), [[0, 2500], [2500, 5000], [5000, 7500]])
    np.testing.assert_array_equal(get_segments(raw), _mne_segments(raw))


def test_half_pair_is_completed():
    raw = _add(_raw(), [4.0], ["BAD boundary"])
    assert get_segments(raw).shape == (1, 2)        # MNE's filter would not split here
    normalize_boundaries(raw, verbose=False)
    assert sorted(_descs(raw)) == ["BAD boundary", "EDGE boundary"]
    assert get_segments(raw).shape == (2, 2)


def test_boundary_with_duration_uses_onset():
    # EEGLAB stores the length of the removed data as the boundary duration
    raw = _add(_raw(), [4.0], ["boundary"], durations=[3.2])
    np.testing.assert_array_equal(normalize_boundaries(raw, verbose=False), [1000])
    np.testing.assert_array_equal(get_segments(raw), [[0, 1000], [1000, raw.n_times]])


def test_new_segment_first_sample_ignored():
    raw = _add(_raw(), [0.0, 6.0], ["New Segment/", "New Segment/"])
    np.testing.assert_array_equal(normalize_boundaries(raw, verbose=False), [1500])
    assert _descs(raw).count("EDGE boundary") == 1


def test_case_insensitive_and_custom_patterns():
    raw = _add(_raw(), [2.0, 6.0], ["BOUNDARY", "my_cut"])
    np.testing.assert_array_equal(normalize_boundaries(raw, verbose=False), [500])
    np.testing.assert_array_equal(
        normalize_boundaries(raw, patterns=BOUNDARY_PATTERNS + ("my_cut",), verbose=False),
        [500, 1500])


def test_empty_patterns_do_nothing():
    raw = _add(_raw(), [4.0], ["boundary"])
    normalize_boundaries(raw, patterns=(), verbose=False)
    assert _descs(raw) == ["boundary"]


def test_other_annotations_untouched():
    raw = _add(_raw(), [1.0, 4.0, 7.0], ["BAD_blink", "boundary", "stim/1"], durations=[0.5, 0, 0])
    normalize_boundaries(raw, verbose=False)
    assert sorted(_descs(raw)) == sorted(["BAD_blink", "boundary", "stim/1",
                                          "BAD boundary", "EDGE boundary"])
    np.testing.assert_array_equal(get_segments(raw), [[0, 1000], [1000, raw.n_times]])


@pytest.mark.parametrize("first_samp,meas_date", FRAMES)
def test_acq_skip_span_left_out(first_samp, meas_date):
    raw = _add(_raw(first_samp=first_samp, meas_date=meas_date),
               [2.0, 6.0], ["BAD_ACQ_SKIP", "boundary"], durations=[1.0, 0.0])
    normalize_boundaries(raw, verbose=False)
    segs = get_segments(raw)
    np.testing.assert_array_equal(segs, [[0, 500], [750, 1500], [1500, raw.n_times]])
    np.testing.assert_array_equal(segs, _mne_segments(raw))
    np.testing.assert_array_equal(get_boundaries(raw), [1500])


def test_crop_keeps_boundaries():
    raw = mne.concatenate_raws([_raw(seed=i) for i in range(3)], verbose="ERROR")
    cropped = raw.copy().crop(5.0, 25.0)      # samples 1250..6250
    np.testing.assert_array_equal(get_segments(cropped),
                                  [[0, 1250], [1250, 3750], [3750, cropped.n_times]])
    np.testing.assert_array_equal(get_segments(cropped), _mne_segments(cropped))


def test_filter_respects_normalized_eeglab_boundary():
    # a level step at the boundary must not ring after a high-pass
    a, b = _raw(seed=1), _raw(seed=2, offset=50e-6)
    raw = mne.io.RawArray(np.c_[a.get_data(), b.get_data()], a.info, verbose="ERROR")
    _add(raw, [10.0], ["boundary"])
    across = raw.copy().filter(0.5, None, verbose="ERROR").get_data()
    normalize_boundaries(raw, verbose=False)
    split = raw.copy().filter(0.5, None, verbose="ERROR").get_data()
    parts = np.c_[a.copy().filter(0.5, None, verbose="ERROR").get_data(),
                  b.copy().filter(0.5, None, verbose="ERROR").get_data()]
    np.testing.assert_allclose(split, parts, atol=1e-12)
    assert np.abs(across - parts).max() > 5e-6


def test_artifacts_segments_method():
    from apice.artifacts_structure import ArtifactsRaw
    from apice.artifacts_sync import AlignmentError
    raw = _add(_raw(first_samp=300), [4.0], ["boundary"])
    normalize_boundaries(raw, verbose=False)
    art = ArtifactsRaw.from_raw(raw, verbose=False)
    np.testing.assert_array_equal(art.segments(raw), [[0, 1000], [1000, raw.n_times]])
    with pytest.raises(AlignmentError):
        art.segments(raw.copy().crop(1.0, None))


# ------------------------------------------------------------------ step 2: filtering, ZapLine, resampling
def _two_parts(n=2500, line=False):
    """Two unrelated recordings (level jump) joined with an EEGLAB-style boundary."""
    names = ["Fz", "Cz", "Pz", "Oz", "C3", "C4"]
    info = mne.create_info(names, SF, "eeg")
    rng = np.random.default_rng(3)
    t = np.arange(n) / SF
    parts = []
    for k in range(2):
        x = rng.standard_normal((len(names), n)) * 5e-6 + k * 40e-6
        if line:
            x += np.outer(rng.uniform(1, 2, len(names)), np.sin(2 * np.pi * 50 * t + k)) * 10e-6
        parts.append(mne.io.RawArray(x, info.copy(), verbose="ERROR"))
    raw = mne.io.RawArray(np.c_[parts[0].get_data(), parts[1].get_data()], info.copy(), verbose="ERROR")
    _add(raw, [n / SF], ["boundary"])
    return raw, parts


def test_apice_filter_per_segment_after_normalize():
    from apice.filter import Filter
    raw, parts = _two_parts()
    normalize_boundaries(raw, verbose=False)
    Filter(raw, l_freq=0.5, h_freq=30, n_jobs=1)
    for p in parts:
        Filter(p, l_freq=0.5, h_freq=30, n_jobs=1)
    np.testing.assert_allclose(raw.get_data(), np.c_[parts[0].get_data(), parts[1].get_data()], atol=1e-12)


def test_apice_filter_uses_edge_padding():
    # 'edge' padding (EEGLAB firfilt) by default; MNE's default reflect padding differs at segment ends
    from apice.filter import FILTER_PAD, Filter
    assert FILTER_PAD == "edge"
    raw, _ = _two_parts()
    normalize_boundaries(raw, verbose=False)
    got = raw.copy()
    Filter(got, l_freq=0.5, h_freq=30, n_jobs=1)
    exp = raw.copy().filter(None, 30, pad="edge", verbose="ERROR").filter(0.5, None, pad="edge", verbose="ERROR")
    mne_default = raw.copy().filter(None, 30, verbose="ERROR").filter(0.5, None, verbose="ERROR")
    np.testing.assert_allclose(got.get_data(), exp.get_data(), atol=1e-12)
    assert np.abs(got.get_data() - mne_default.get_data()).max() > 1e-7


def test_zapline_chunks_within_segments():
    from apice.filter import ZapLine
    bounds, n_short = ZapLine._segment_chunk_bounds(np.array([[0, 1000], [1000, 1100], [1100, 9000]]),
                                                    chunk_size=3000, min_samples=250)
    assert n_short == 1
    assert bounds == [(0, 1000), (1100, 4100), (4100, 7100), (7100, 9000)]


def test_zapline_equals_per_part():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from apice.filter import ZapLine
    raw, parts = _two_parts(n=int(40 * SF), line=True)
    normalize_boundaries(raw, verbose=False)
    out = []
    for r in [raw, *parts]:
        _, fig = ZapLine(r, fline=50, chunk_duration=30, n_jobs=1).apply(r)
        plt.close(fig)
        out.append(r.get_data())
    np.testing.assert_allclose(out[0], np.c_[out[1], out[2]], atol=1e-15)


def test_resample_without_boundaries_is_plain_resample():
    from apice.boundaries import resample_by_segment
    raw = _raw()
    ref = raw.copy().resample(125.0, verbose="ERROR")
    out = resample_by_segment(raw.copy(), 125.0, verbose=False)
    np.testing.assert_allclose(out.get_data(), ref.get_data())


@pytest.mark.parametrize("meas_date", [None, datetime(2020, 1, 1, tzinfo=timezone.utc)])
def test_resample_by_segment(meas_date):
    from apice.boundaries import resample_by_segment
    raw, parts = _two_parts()
    if meas_date is not None:
        raw.set_meas_date(meas_date)
        raw.set_annotations(mne.Annotations([raw.first_time + 10.0], [0.0], ["boundary"],
                                            orig_time=meas_date))
    _add(raw, [3.0, 15.0], ["stim/1", "stim/2"])
    normalize_boundaries(raw, verbose=False)
    out = resample_by_segment(raw, 125.0, verbose=False)
    ref = [p.copy().resample(125.0, verbose="ERROR").get_data() for p in parts]
    assert out.info["sfreq"] == 125.0
    np.testing.assert_allclose(out.get_data(), np.c_[ref[0], ref[1]], atol=1e-12)
    np.testing.assert_array_equal(get_segments(out), [[0, 1250], [1250, 2500]])
    d = sorted(_descs(out))
    assert d == sorted(["BAD boundary", "EDGE boundary", "boundary", "stim/1", "stim/2"]), d
    on = {str(desc): o for desc, o in zip(out.annotations.description,
                                          out.annotations.onset - out.first_time)}
    assert on["stim/1"] == pytest.approx(3.0) and on["stim/2"] == pytest.approx(15.0)


def test_initial_steps_normalize_and_resample():
    from apice.pipeline import preprocess_initial_steps
    raw, parts = _two_parts()
    raw.set_montage("standard_1020")
    out, _ = preprocess_initial_steps(raw, resample_freq=125.0, l_freq=0.5, h_freq=30, n_jobs=1)
    assert out.info["sfreq"] == 125.0
    np.testing.assert_array_equal(get_segments(out), [[0, 1250], [1250, 2500]])
    # a level jump at the boundary leaves no ringing: the samples just before
    # and after the boundary stay small after the high-pass
    x = out.get_data()
    assert np.abs(x[:, 1200:1300]).max() < 30e-6
    out2, _ = preprocess_initial_steps(_two_parts()[0].set_montage("standard_1020"), boundaries=None,
                                       l_freq=0.5, h_freq=30, n_jobs=1)
    assert get_segments(out2).shape == (1, 2)


# ------------------------------------------------------------------ step 3: mask post-processing per segment
from apice.utils import (include_short_bad_segments, mask_bad_segments,  # noqa: E402
                         reject_short_good_segments)


def _bt(n, *runs):
    m = np.zeros(n, bool)
    for s, e in runs:
        m[s:e] = True
    return m


def test_mask_stops_at_break():
    bt = _bt(100, (45, 50))
    out, _ = mask_bad_segments(bt, 10)
    np.testing.assert_array_equal(np.where(out)[0][[0, -1]], [35, 59])
    out, chg = mask_bad_segments(bt, 10, breaks=[50])
    np.testing.assert_array_equal(np.where(out)[0][[0, -1]], [35, 49])
    assert not out[50:].any() and chg[35:45].all()


def test_short_good_judged_per_segment():
    # good run 48..55 (8 samples) cut by a break at 52: 4 + 4 samples
    bt = _bt(100, (0, 48), (56, 100))
    assert not reject_short_good_segments(bt, 5)[0][48:56].any()
    assert reject_short_good_segments(bt, 5, breaks=[52])[0][48:56].all()


def test_short_bad_judged_per_segment():
    # bad run 47..53 (6 samples) cut by a break at 50: 3 + 3 samples
    bt = _bt(100, (47, 53))
    assert include_short_bad_segments(bt, 5)[0][47:53].all()
    assert not include_short_bad_segments(bt, 5, breaks=[50])[0].any()


def test_breaks_none_or_empty_unchanged_2d():
    rng = np.random.default_rng(0)
    m = rng.random((4, 300)) > 0.9
    for f, arg in ((mask_bad_segments, 7), (reject_short_good_segments, 5), (include_short_bad_segments, 3)):
        ref = f(m, arg, axis=1)
        for br in (None, [], [0, 300]):
            np.testing.assert_array_equal(f(m, arg, axis=1, breaks=br)[0], ref[0])
        # with a break: identical to running each side separately
        out = f(m, arg, axis=1, breaks=[120])[0]
        np.testing.assert_array_equal(out, np.c_[f(m[:, :120], arg, axis=1)[0], f(m[:, 120:], arg, axis=1)[0]])


def _art_with_boundary():
    from apice.artifacts_structure import ArtifactsRaw
    raw = _add(_raw(n=5000), [10.0], ["boundary"])   # boundary at sample 2500
    normalize_boundaries(raw, verbose=False)
    art = ArtifactsRaw.from_raw(raw, verbose=False)
    return raw, art


def test_artifacts_breaks_and_define_bcbt():
    raw, art = _art_with_boundary()
    np.testing.assert_array_equal(art.breaks, [2500])
    art.params.update(min_bad_time=0.0, mask_time=0.5, min_good_time=0.0)
    art.BCT[:, 2400:2500] = True          # bad on all channels just before the boundary
    art.define_bcbt()
    bt = np.asarray(art.BT).reshape(-1)
    assert bt[2400 - 125:2500].all()      # masked 0.5 s before
    assert not bt[2500:].any()            # ... but not after the boundary


def test_prepare_refreshes_breaks():
    from apice.steps import prepare
    raw, art = _art_with_boundary()
    art.breaks = np.array([], int)
    prepare(raw, art, verbose=False)
    np.testing.assert_array_equal(art.breaks, [2500])
    cropped = raw.copy().crop(12.0, None)  # boundary cropped away
    prepare(cropped, art, verbose=False)
    assert art.breaks.size == 0


def test_mask_post_detection_class_uses_breaks():
    from apice.artifacts_detection import Mask
    raw, art = _art_with_boundary()
    art.BCT[1, 2490:2500] = True
    raw.artifacts = art
    try:
        changed = Mask.apply_mask(raw, 0.2)       # 50 samples
    finally:
        del raw.artifacts
    assert changed[1, 2440:2490].all() and not changed[1, 2500:].any()


# ------------------------------------------------------------------ step 4: detector features per segment
import apice.artifacts_detection as AD  # noqa: E402


def _jump_raw(n_part=int(30 * SF), n_ch=8, seed=5):
    """Two parts with unrelated statistics (level and variance jump) joined by
    a boundary; returns the joined Raw (normalized) and the two parts."""
    rng = np.random.default_rng(seed)
    info = mne.create_info([f"E{i}" for i in range(n_ch)], SF, "eeg")
    common = rng.standard_normal((2, n_part))
    x1 = rng.standard_normal((n_ch, n_part)) * 5e-6 + np.outer(np.ones(n_ch), common[0]) * 3e-6
    x2 = (rng.standard_normal((n_ch, n_part)) * 10e-6 + np.outer(np.ones(n_ch), common[1]) * 3e-6
          + rng.uniform(80e-6, 120e-6, (n_ch, 1)))
    parts = [mne.io.RawArray(x, info.copy(), verbose="ERROR") for x in (x1, x2)]
    raw = mne.io.RawArray(np.c_[x1, x2], info.copy(), verbose="ERROR")
    _add(raw, [n_part / SF], ["boundary"])
    normalize_boundaries(raw, verbose=False)
    return raw, parts


def _features(det, raw, art=None):
    if art is not None:
        raw.artifacts = art
    try:
        det.compute(raw)
    finally:
        if art is not None:
            del raw.artifacts
    return [getattr(det, a) for a in ("_data", "_data_fast", "_data_diff") if hasattr(det, a)]


DETECTORS = [
    lambda: AD.Amplitude(verbose=False),
    lambda: AD.RunningAverage(verbose=False),
    lambda: AD.TimeVariance(verbose=False),
    lambda: AD.MaxChange(verbose=False),
    lambda: AD.Power(time_window=4, time_window_step=2, verbose=False),
    lambda: AD.ChannelCorr(time_window=4, time_window_step=2, verbose=False),
    lambda: AD.FlatChannel(time_window=4, time_window_step=2, verbose=False),
]


@pytest.mark.parametrize("make", DETECTORS)
def test_detector_features_equal_separate_parts(make):
    from apice.artifacts_structure import ArtifactsRaw
    raw, parts = _jump_raw()
    art = ArtifactsRaw.from_raw(raw, verbose=False)
    joined = _features(make(), raw, art)
    sep = [_features(make(), p) for p in parts]
    for k, f in enumerate(joined):
        np.testing.assert_allclose(f, np.c_[sep[0][k], sep[1][k]], rtol=1e-10, atol=1e-18)


def test_cross_electrodes_windows_do_not_cross():
    # z-scored over the whole recording, so not equal to separate parts; but
    # each segment's value only depends on its own samples
    from apice.artifacts_structure import ArtifactsRaw
    raw, _ = _jump_raw()
    art = ArtifactsRaw.from_raw(raw, verbose=False)
    a = _features(AD.CrossElectrodesOutlier(verbose=False), raw, art)[0]
    raw2 = raw.copy()
    raw2._data[:, 7500:] = raw2._data[:, 7500:][:, ::-1]     # change only segment 2
    b = _features(AD.CrossElectrodesOutlier(verbose=False), raw2, art)[0]
    sd = lambda r: r._data.std(axis=1, keepdims=True)    # same global SD: reversal keeps it
    np.testing.assert_allclose(sd(raw), sd(raw2))
    np.testing.assert_allclose(a[:, :7500], b[:, :7500])


def test_level_jump_at_boundary_not_flagged():
    from apice.artifacts_structure import ArtifactsRaw
    raw, _ = _jump_raw()
    b = 7500
    flagged = {}
    for with_breaks in (False, True):
        art = ArtifactsRaw.from_raw(raw, verbose=False)
        if not with_breaks:
            art.breaks = np.array([], int)
        det = AD.MaxChange(verbose=False)
        raw.artifacts = art
        try:
            det.compute(raw)
            _, bct = det.reject(raw)
        finally:
            del raw.artifacts
        flagged[with_breaks] = np.asarray(bct)[:, b - 10:b + 10].mean()
    assert flagged[False] > 0.5, flagged  # the jump looks like an artifact across the boundary
    assert flagged[True] < 0.05, flagged   # per segment it is not there


def test_short_segment_not_computed():
    from apice.artifacts_structure import ArtifactsRaw
    raw, _ = _jump_raw()
    # an extra boundary 1 s before the end: a 1 s segment (< 0.5 x 4 s window)
    _add(raw, [raw.times[-1] + 1 / SF - 1.0], ["boundary"])
    normalize_boundaries(raw, verbose=False)
    art = ArtifactsRaw.from_raw(raw, verbose=False)
    f = _features(AD.Power(time_window=4, time_window_step=2, verbose=False), raw, art)[0]
    assert np.isnan(f[:, -250:]).all() and not np.isnan(f[:, :-250]).any()
    # a 1 s segment with a 1.5 s window (>= 50 %): computed with one 1 s window
    f = _features(AD.Power(time_window=1.5, time_window_step=0.5, verbose=False), raw, art)[0]
    assert not np.isnan(f).any()


# ------------------------------------------------------------------ step 5: corrections per segment
import apice.artifacts_correction as AC  # noqa: E402


def test_segment_bounds():
    from apice.artifacts_structure import ArtifactsRaw
    raw, _ = _jump_raw()
    art = ArtifactsRaw.from_raw(raw, verbose=False)
    raw.artifacts = art
    try:
        np.testing.assert_array_equal(AC._segment_bounds(raw, raw.n_times), [[0, 7500], [7500, 15000]])
        art.breaks = np.array([], int)
        np.testing.assert_array_equal(AC._segment_bounds(raw, raw.n_times), [[0, 15000]])
    finally:
        del raw.artifacts


def test_pca_segments_split_and_masked_within_parts():
    bad = np.zeros(1000, int)
    bad[490:510] = 1                                   # straddles the boundary at 500
    it = np.ones(1000, bool)
    across = AC._find_bad_segments_pca(bad, it, 1, 1000, mask=5, maxtime=100)
    split = AC._find_bad_segments_pca(bad, it, 1, 1000, mask=5, maxtime=100,
                                      bounds=[(0, 500), (500, 1000)])
    assert np.asarray(across).tolist() == [[485, 515]]
    assert np.asarray(split).tolist() == [[485, 500], [500, 515]]


def test_modify_rej_blocks_restart_at_boundary():
    rej = np.zeros((2, 450), int)
    rej[0, 230:260] = 1                                # 30 samples in part 2, block [230, 330)
    out = AC._modify_rej(rej, segment_samples=100, max_samples=20, bounds=[(0, 230), (230, 450)])
    assert out[0, 230:330].all() and not out[0, :230].any() and not out[0, 330:].any()
    # a run straddling the boundary is judged per part: 15 + 15 samples, both below the limit
    rej = np.zeros((1, 450), int)
    rej[0, 215:245] = 1
    out = AC._modify_rej(rej, segment_samples=100, max_samples=20, bounds=[(0, 230), (230, 450)])
    assert not out.any()
    assert AC._modify_rej(rej, segment_samples=100, max_samples=20)[0, 200:300].all()


def test_find_segments_change_cuts_at_boundary():
    rej = np.zeros((2, 100), int)
    rej[0, 40:60] = 1
    assert AC._find_segments_change(rej).tolist() == [[0, 40], [40, 60], [60, 100]]
    assert AC._find_segments_change(rej, [50]).tolist() == [[0, 40], [40, 50], [50, 60], [60, 100]]


def _pca_with_artifact_before_boundary(with_breaks):
    from apice.artifacts_structure import ArtifactsRaw
    raw, _ = _jump_raw()
    b = 7500
    rng = np.random.default_rng(1)
    raw._data[:, b - 30:b - 10] += rng.normal(0, 1, (raw.info["nchan"], 1)) * 200e-6
    orig = raw.get_data().copy()
    art = ArtifactsRaw.from_raw(raw, verbose=False)
    if not with_breaks:
        art.breaks = np.array([], int)
    art.BCT[:, b - 30:b - 10] = True
    with contextlib.redirect_stdout(io.StringIO()):
        art.define_bcbt()
    raw.artifacts = art
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            data, interp = AC.TargetPCA.apply_target_PCA(raw, max_time=0.2, mask_time=0.05)
    finally:
        del raw.artifacts
    return orig, data, interp, b


def test_target_pca_does_not_cross_boundary():
    orig, data, interp, b = _pca_with_artifact_before_boundary(True)
    assert interp[:, b - 30:b - 10].all()
    assert not interp[:, b:].any()                       # mask clipped at the boundary
    np.testing.assert_allclose(data[:, b:], orig[:, b:], rtol=0, atol=1e-15)   # no splice offset carried over
    assert np.abs(data[:, b - 30:b - 10] - orig[:, b - 30:b - 10]).max() > 50e-6
    # without boundaries the mask and the splicing reach into the second part
    orig, data, interp, b = _pca_with_artifact_before_boundary(False)
    assert interp[:, b:].any()
    assert np.abs(data[:, b:] - orig[:, b:]).max() > 1e-6


def test_segment_spline_intervals_do_not_cross_boundary(monkeypatch):
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
    from synthetic import SyntheticEEG
    from conftest import attach_artifacts, quiet
    s = SyntheticEEG(32, duration=20, seed=1)
    raw, _ = s.build()
    b = int(10 * raw.info["sfreq"])
    _add(raw, [10.0], ["boundary"])
    normalize_boundaries(raw, verbose=False)
    r = quiet(attach_artifacts, raw)
    np.testing.assert_array_equal(r.artifacts.breaks, [b])
    ch = r.ch_names.index("C3")
    r.artifacts.BCT[ch, b - 60:b + 60] = True
    quiet(r.artifacts.define_bcbt)
    seen = []
    real = AC._interpolate_spline_segment_task

    def spy(raw_, data2d, start, end, *a, **k):
        seen.append((start, end))
        return real(raw_, data2d, start, end, *a, **k)
    monkeypatch.setattr(AC, "_interpolate_spline_segment_task", spy)
    quiet(AC.SegmentSphericalSplineInterpolation(baseline=None, parallelize_mode="channels").correct, r)
    assert seen and all(e <= b or st >= b for st, e in seen), seen
    assert any(e == b for st, e in seen) and any(st == b for st, e in seen)


# ------------------------------------------------------------------ step 6: epochs
@pytest.mark.parametrize("reject_by_annotation", [False, True])
def test_epochs_spanning_a_boundary_are_dropped(reject_by_annotation):
    from apice.artifacts_structure import ArtifactsRaw
    raw, _ = _jump_raw()
    b = 7500
    art = ArtifactsRaw.from_raw(raw, verbose=False)
    # epoch window [-50, +200] samples (tmin -0.2 s, tmax 0.8 s at 250 Hz)
    onsets = [2000, b - 100, b + 20, b + 50, 10000]
    events = np.c_[onsets, np.zeros(5, int), np.ones(5, int)]
    with contextlib.redirect_stdout(io.StringIO()):
        epochs, eart = art.segment(raw, events, {"x": 1}, reject_by_annotation=reject_by_annotation,
                                   tmin=-0.2, tmax=0.8, baseline=None, preload=True, verbose=False)
    # b + 50 starts exactly at the boundary (first sample of part 2): kept
    assert epochs.events[:, 0].tolist() == [2000, b + 50, 10000]
    reasons = [r for r in epochs.drop_log if r]
    assert len(reasons) == 2
    if not reject_by_annotation:
        assert all(r == ("boundary",) for r in reasons)
    assert np.asarray(eart.BCT).shape[0] == 3
