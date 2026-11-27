"""Segment-wise spherical spline correction: no discontinuities at segment edges.

Detection is bypassed: the ground-truth mask is written into BCT so these tests
only exercise the correction + realignment ("splicing") step.

To make missing realignment visible, the corrupted channels also carry a
channel-specific DC offset over the whole recording (as un-high-passed EEG
does).  The spline estimate comes from neighbours that do not share this
offset, so without realignment every segment edge would show a jump of about
``OFFSET`` volts.
"""

import numpy as np
import pytest

from apice.standard_conf import cfg_correction_spline_segments
from conftest import attach_artifacts, quiet, step
from synthetic import SyntheticEEG

OFFSET = 200e-6  # >> sample-to-sample steps of the background


def _edges(mask_1d):
    """Sample indices b where mask changes between b-1 and b."""
    return np.where(np.diff(mask_1d.astype(int)) != 0)[0] + 1


def _setup(placement, seed=0):
    s = SyntheticEEG(32, duration=20, seed=seed)
    chs = ["C3", "CP1"]
    if placement == "start":
        target = s.add_glitch(chs, onset="start", duration=0.2)
        target = s.add_motion("C3", after=target, duration=1.0, radius=0.0)
    elif placement == "end":
        target = s.add_motion("C3", onset="end", duration=1.0, radius=0.0)
    elif placement in ("between", "one_bad_boundary"):
        target = s.add_motion("C3", onset=8.0, duration=1.0, radius=0.0)
    else:  # pragma: no cover
        raise ValueError(placement)
    raw, truth = s.build()
    corrupted = sorted({c for ev in truth.events for c in ev.channels})
    raw._data[corrupted] += OFFSET

    r = quiet(attach_artifacts, raw)
    r.artifacts.BCT[:] = truth.mask
    good_neighbour_edge = None
    if placement == "one_bad_boundary":
        # all channels bad right after the artifact -> a bad-time (BT) segment
        ev = truth.events[target]
        bt_stop = ev.stop + int(0.5 * r.info["sfreq"])
        r.artifacts.BCT[:, ev.stop:bt_stop] = True
        good_neighbour_edge = "start"
    quiet(r.artifacts.define_bcbt)
    return r, truth, corrupted, good_neighbour_edge


def _typical_step(x):
    return np.percentile(np.abs(np.diff(x)), 99)


@pytest.mark.parametrize("method", [1, "trend", "adaptive"])
@pytest.mark.parametrize("placement", ["start", "end", "between", "one_bad_boundary"])
def test_spline_segments_no_edge_discontinuity(placement, method):
    """Method 1 makes edges continuous by construction (strict tolerance).
    'trend' matches the segment to a robust trend of the surrounding data, not
    to the single neighbouring sample, so a residual step of the size of the
    local activity is expected; it must still remove the realignment offset."""
    r, truth, corrupted, only = _setup(placement)
    before = r.get_data().copy()
    cfg = cfg_correction_spline_segments(parallelize_mode="channels", splice_method=method)
    cfg["n_jobs"] = 1
    quiet(step, r, "correct_spline_segments", cfg=cfg)
    after = r.get_data()
    cct = np.asarray(r.artifacts.CCT, dtype=bool)
    bt = np.asarray(r.artifacts.BT, dtype=bool).ravel()

    # something was corrected on every corrupted channel, and only there (+ mask)
    for ch in corrupted:
        assert cct[ch].any(), f"{r.ch_names[ch]} not corrected"
        art = truth.mask[ch]
        assert np.abs(after[ch, art]).max() < np.abs(before[ch, art]).max()

    for ch in corrupted:
        x = after[ch]
        tol = 2 * _typical_step(before[ch, ~truth.mask[ch]])
        assert OFFSET > 5 * tol, "test would not detect a missing realignment"
        if method in ("trend", "adaptive"):
            tol = OFFSET / 4
        edges = _edges(cct[ch])
        assert len(edges) >= 1
        for b in edges:
            entering = cct[ch, b]  # True: good->corrected edge
            if only == "start" and not entering:
                continue  # this edge borders the bad-time segment
            if bt[b - 1] or bt[b]:
                continue
            jump = abs(x[b] - x[b - 1])
            assert jump <= tol, (
                f"{placement}: {r.ch_names[ch]} jump {jump * 1e6:.1f} uV at sample {b} "
                f"(tolerance {tol * 1e6:.1f} uV)")


def test_spline_segments_clean_data_untouched():
    raw, _ = SyntheticEEG(32, duration=10, seed=1).build()
    r = quiet(attach_artifacts, raw)
    before = r.get_data().copy()
    cfg = cfg_correction_spline_segments(parallelize_mode="channels")
    cfg["n_jobs"] = 1
    quiet(step, r, "correct_spline_segments", cfg=cfg)
    np.testing.assert_array_equal(r.get_data(), before)
    assert not np.asarray(r.artifacts.CCT).any()


@pytest.mark.parametrize("placement", ["start", "between"])
def test_spline_segments_method1_leaves_uncorrected_channels_untouched(placement):
    """Bug of the original method 1: channels not interpolated were shifted at
    every segment boundary. Now only the corrected channels change."""
    r, truth, corrupted, _ = _setup(placement)
    before = r.get_data().copy()
    # splicing alone: no drift correction (it filters every channel)
    cfg = cfg_correction_spline_segments(parallelize_mode="channels", splice_method=1, baseline=None)
    cfg["n_jobs"] = 1
    quiet(step, r, "correct_spline_segments", cfg=cfg)
    after = r.get_data()
    cct = np.asarray(r.artifacts.CCT, dtype=bool)
    untouched = [ch for ch in range(len(r.ch_names)) if not cct[ch].any()]
    assert len(untouched) > 20
    np.testing.assert_array_equal(after[untouched], before[untouched])

    r2, *_ = _setup(placement)
    cfg["splice_method"] = "1_legacy_buggy"
    with pytest.warns(UserWarning, match="bug"):
        quiet(step, r2, "correct_spline_segments", cfg=cfg)
    assert np.abs(r2.get_data()[untouched] - before[untouched]).max() > 0


def test_drift_correction_inside_the_spline_segment_correction():
    """The 'baseline' setting: high-pass after the correction (default), none
    when nothing was corrected or with baseline=None."""
    from apice.filter import Filter
    r, truth, corrupted, _ = _setup("between")
    r_none, *_ = _setup("between")
    r_hp, *_ = _setup("between")
    cfg = cfg_correction_spline_segments(parallelize_mode="channels")
    cfg["n_jobs"] = 1
    assert cfg["baseline"] == {"method": "highpass", "l_freq": 0.1}
    quiet(step, r, "correct_spline_segments", cfg=cfg)
    quiet(step, r_none, "correct_spline_segments", cfg=dict(cfg, baseline=None))
    quiet(Filter, r_none, l_freq=0.1, h_freq=None, n_jobs=1)          # former pipeline: filter after
    np.testing.assert_allclose(r.get_data(), r_none.get_data(), rtol=0, atol=1e-20)
    # nothing to correct: data untouched
    raw, _ = SyntheticEEG(32, duration=10, seed=1).build()
    clean = quiet(attach_artifacts, raw)
    before = clean.get_data().copy()
    quiet(step, clean, "correct_spline_segments", cfg=cfg)
    np.testing.assert_array_equal(clean.get_data(), before)
    with pytest.raises(ValueError):
        from apice.artifacts_correction import SegmentSphericalSplineInterpolation
        SegmentSphericalSplineInterpolation(baseline={"method": "detrend"})
