"""Splicing of corrected segments (method 1, 'trend', 'adaptive').

See the 2026-11 splicing study: segment-only trend replacement leaves good
data untouched and is robust to artifact edges missed by detection.
"""

import numpy as np
import pytest

from apice.artifacts_correction import _splice_segments

SF = 250


def _clean(n=SF * 20, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / SF
    slow = 15e-6 * np.sin(2 * np.pi * 0.3 * t + 1.0)
    fast = np.convolve(rng.normal(0, 4e-6, n), np.ones(5) / 5, mode="same")
    return slow + fast


def _corrupt(x, I, F, offset=80e-6, slope=40e-6):
    y = x.copy()
    y[I:F] += offset + slope * np.linspace(-1, 1, F - I)
    return y


def _trend(y, I, F, n_ep=None, **kw):
    n = y.size
    epoch_if = np.array([0, n]) if n_ep is None else np.array([[k * n // n_ep, (k + 1) * n // n_ep] for k in range(n_ep)])
    kw.setdefault("window", SF)
    kw.setdefault("guard", 5)
    return np.squeeze(_splice_segments(y, np.array([[I, F]]), epoch_if, method="trend", **kw))


def test_trend_restores_segment_and_leaves_good_data_untouched():
    x = _clean()
    I, F = 2000, 2250
    y = _corrupt(x, I, F)
    out = _trend(y, I, F)
    good = np.ones(x.size, bool)
    good[I:F] = False
    np.testing.assert_array_equal(out[good], y[good])
    err_before = np.sqrt(np.mean((y[I:F] - x[I:F]) ** 2))
    err_after = np.sqrt(np.mean((out[I:F] - x[I:F]) ** 2))
    assert err_after < 0.25 * err_before


def test_trend_is_robust_to_missed_artifact_edges():
    """An undetected 40 ms tail of the artifact next to the segment must not
    drag the segment level (it does with a single-sample anchor)."""
    x = _clean(seed=1)
    I, F = 2000, 2250
    y = _corrupt(x, I, F)
    y[I - 10:I] += 150e-6          # artifact tail outside the marked segment
    y[F:F + 10] += 150e-6
    bct = np.zeros(x.size, bool)   # ...and not detected
    out = _trend(y, I, F, bct=bct)
    err_before = np.sqrt(np.mean((y[I:F] - x[I:F]) ** 2))
    err_after = np.sqrt(np.mean((out[I:F] - x[I:F]) ** 2))
    assert err_after < 0.3 * err_before


def test_trend_uses_only_data_of_the_same_epoch():
    """A segment at the start of epoch 1 must not depend on epoch 0."""
    x = _clean(seed=2)
    n = x.size
    I, F = n // 2, n // 2 + 200
    y = _corrupt(x, I, F)
    y_shifted = y.copy()
    y_shifted[: n // 2] += 300e-6                   # epoch 0 at another level
    a = _trend(y, I, F, n_ep=2)
    b = _trend(y_shifted, I, F, n_ep=2)
    np.testing.assert_allclose(a[I:F], b[I:F], rtol=0, atol=1e-15)
    # one-sided: only the level is matched, to the mean of the next window,
    # so slow activity limits the accuracy (the slope cannot be estimated)
    assert abs(np.mean(a[I:F] - x[I:F])) < 0.3 * abs(np.mean(y[I:F] - x[I:F]))


def test_trend_changes_only_corrected_channels():
    x = np.vstack([_clean(seed=s) for s in range(3)])
    I, F = 2000, 2250
    y = x.copy()
    y[1] = _corrupt(x[1], I, F)
    corrected = np.zeros_like(y, bool)
    corrected[1, I:F] = True
    out = _splice_segments(y, np.array([[I, F]]), np.array([0, y.shape[1]]), method="trend",
                           corrected=corrected, window=SF, guard=5)
    np.testing.assert_array_equal(out[[0, 2]], y[[0, 2]])
    assert not np.array_equal(out[1, I:F], y[1, I:F])


def test_trend_excludes_bad_samples_from_the_fit():
    x = _clean(seed=3)
    I, F = 2000, 2250
    y = _corrupt(x, I, F)
    y[F + 5:F + 200] += 300e-6                      # bad data right after
    bct = np.zeros(x.size, bool)
    bct[F + 5:F + 200] = True
    out = _trend(y, I, F, bct=bct, align_bad_times=False)
    ref = _trend(np.where(bct, x, y), I, F, bct=bct, align_bad_times=False)
    # the bad block does not influence the result at all
    np.testing.assert_allclose(out[I:F], ref[I:F], rtol=0, atol=1e-15)


def test_method1_ramp_stays_within_the_bad_run():
    """Review #2: the ramp ran from the previous boundary and tilted good data."""
    d = np.zeros(400)
    d[100:200] = 500.0                              # bad time
    bt = np.zeros(400, bool)
    bt[100:200] = True
    out = np.squeeze(_splice_segments(d, np.array([[200, 250]]), np.array([0, 400]), bt=bt, method=1))
    np.testing.assert_array_equal(out[:100], 0.0)


# ------------------------------------------------------------- adaptive
def _splice(y, segs, method, n=None, **kw):
    n = y.size if n is None else n
    kw.setdefault("window", SF)
    kw.setdefault("guard", 5)
    kw.setdefault("step_window", 4 * SF)
    kw.setdefault("step_min", SF)
    kw.setdefault("null_step", SF // 10)
    return np.squeeze(_splice_segments(y, np.array(segs), np.array([0, n]), method=method, **kw))


def _step_case(seed=4, jump=200e-6, tail=0, corrected_by="spline"):
    """Step artifact as in the user's sketch: the baseline jumps and stays
    high; only the jump itself is marked (corrected). ``tail``: samples of the
    jump left unmarked after the segment (imperfect detection).

    corrected_by='spline': the segment was replaced by an estimate at some
    other level (no jump inside). 'pca': target PCA did not remove the jump,
    which is still inside the segment."""
    x = _clean(seed=seed)
    I, F = 2000, 2025                          # 100 ms marked around the jump
    y = x.copy()
    if corrected_by == "spline":
        y[I:F] += 50e-6                        # interpolated, at a wrong level
    else:
        y[I:F] += np.linspace(0, jump, F - I)  # the jump is still there
    y[F:] += jump                              # the offset that stays
    y[F:F + tail] += 100e-6                    # unmarked end of the jump
    return x, y, I, F


def _rms(a):
    return np.sqrt(np.mean(a ** 2))


def test_adaptive_removes_a_step_like_method1_and_unlike_trend():
    x, y, I, F = _step_case()
    after = slice(F + 50, None)
    m1 = _splice(y, [[I, F]], 1)
    tr = _splice(y, [[I, F]], "trend")
    ad = _splice(y, [[I, F]], "adaptive")
    assert _rms(tr[after] - x[after]) > 150e-6     # trend leaves the offset
    assert _rms(m1[after] - x[after]) < 30e-6
    assert _rms(ad[after] - x[after]) < 15e-6
    np.testing.assert_array_equal(ad[:I], y[:I])   # data before the step untouched


def test_adaptive_removes_a_step_that_target_pca_did_not_correct():
    """The jump is still inside the corrected segment (e.g. target PCA could
    not remove it): method 1 aligns the next data to the segment end, so the
    offset stays; the adaptive method compares the levels outside."""
    x, y, I, F = _step_case(corrected_by="pca")
    after = slice(F + 50, None)
    m1 = _splice(y, [[I, F]], 1)
    ad = _splice(y, [[I, F]], "adaptive")
    assert _rms(m1[after] - x[after]) > 150e-6
    assert _rms(ad[after] - x[after]) < 15e-6


def test_adaptive_step_robust_to_missed_jump_end():
    x, y, I, F = _step_case(tail=8)                # 32 ms of the jump not marked
    after = slice(F + 50, None)
    m1 = _splice(y, [[I, F]], 1)
    ad = _splice(y, [[I, F]], "adaptive")
    assert _rms(ad[after] - x[after]) < 15e-6
    assert _rms(ad[after] - x[after]) < 0.5 * _rms(m1[after] - x[after])


def test_adaptive_transient_artifact_leaves_good_data_untouched():
    """Not a step: only the segment changes; it keeps its own shape and is
    aligned at its edges (single-sample anchors by default)."""
    x = _clean(seed=5)
    I, F = 2000, 2250
    y = _corrupt(x, I, F)
    ad = _splice(y, [[I, F]], "adaptive")
    good = np.ones(y.size, bool)
    good[I:F] = False
    np.testing.assert_array_equal(ad[good], y[good])
    np.testing.assert_allclose([ad[I], ad[F - 1]], [y[I - 1], y[F]], rtol=0, atol=1e-15)
    corr = ad[I:F] - y[I:F]                         # offset + linear ramp only
    np.testing.assert_allclose(np.diff(corr, 2), 0, atol=1e-18)


def _infant_background(n=SF * 20, seed=0):
    """Large delta (0.5-2 Hz, ~70 uV RMS) on top of the default background."""
    rng = np.random.default_rng(seed + 100)
    t = np.arange(n) / SF
    delta = sum(rng.uniform(20e-6, 60e-6) * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.3))
                for f in rng.uniform(0.5, 2.0, 4))
    return _clean(n, seed) + delta


def test_adaptive_keeps_slow_waves_inside_segments():
    """The splicing study found that replacing the segment trend ('trend')
    removes real delta inside segments; edge alignment keeps it."""
    x = _infant_background(seed=7)
    I, F = 2000, 2250                               # 1 s segment
    y = _corrupt(x, I, F)
    ad = _splice(y, [[I, F]], "adaptive")
    tr = _splice(y, [[I, F]], "trend")
    err_ad = _rms(ad[I:F] - x[I:F])
    err_tr = _rms(tr[I:F] - x[I:F])
    assert err_ad < 0.5 * err_tr


@pytest.mark.parametrize("anchor", ["sample", "linear"])
def test_adaptive_anchor_options(anchor):
    x = _clean(seed=8)
    I, F = 2000, 2250
    y = _corrupt(x, I, F)
    ad = _splice(y, [[I, F]], "adaptive", anchor=anchor, anchor_window=SF // 10)
    assert _rms(ad[I:F] - x[I:F]) < 0.5 * _rms(y[I:F] - x[I:F])


def test_adaptive_linear_anchor_robust_to_missed_edges():
    x = _clean(seed=9)
    I, F = 2000, 2250
    y = _corrupt(x, I, F)
    y[I - 8:I] += 150e-6                            # unmarked artifact edges
    y[F:F + 8] += 150e-6
    sample = _splice(y, [[I, F]], "adaptive", anchor="sample")
    linear = _splice(y, [[I, F]], "adaptive", anchor="linear", anchor_window=SF // 10)
    assert _rms(linear[I:F] - x[I:F]) < _rms(sample[I:F] - x[I:F])


def test_adaptive_null_uses_only_good_data():
    """Large artifacts elsewhere, marked as bad, must not change the decision
    (the null distribution is built from good data only)."""
    x = _clean(seed=6)
    I, F = 2000, 2250
    y = _corrupt(x, I, F)
    bct = np.zeros(x.size, bool)
    bct[3000:3500] = True
    y_noisy = y.copy()
    y_noisy[3000:3500] += np.random.default_rng(0).normal(0, 300e-6, 500).cumsum() / 10
    a = _splice(y, [[I, F]], "adaptive", bct=bct)
    b = _splice(y_noisy, [[I, F]], "adaptive", bct=bct)
    good = ~bct
    np.testing.assert_allclose(a[good], b[good], rtol=0, atol=1e-15)


def test_adaptive_reports_its_decisions():
    x, y, I, F = _step_case()
    st = {}
    _splice(y, [[I, F]], "adaptive", stats=st)
    assert st == {"step": 1, "no_step": 0, "undecidable": 0, "long": 0}
    x = _clean(seed=5)
    st = {}
    _splice(_corrupt(x, 2000, 2250), [[2000, 2250]], "adaptive", stats=st)
    assert st == {"step": 0, "no_step": 1, "undecidable": 0, "long": 0}


def _undecidable_step_case():
    """A step with too little clean data before it to estimate the level
    (the segment starts 0.5 s into the epoch; shortest window 1 s)."""
    x, y, _, _ = _step_case(seed=10)
    I, F = SF // 2, SF // 2 + 25
    y = x.copy()
    y[I:F] += 50e-6
    y[F:] += 200e-6
    return x, y, I, F


def test_undecidable_falls_back_to_method1():
    x, y, I, F = _undecidable_step_case()
    st = {}
    ad = _splice(y, [[I, F]], "adaptive", stats=st)
    m1 = _splice(y, [[I, F]], 1)
    assert st["undecidable"] == 1
    np.testing.assert_allclose(ad, m1, rtol=0, atol=1e-15)


def test_undecidable_edges_option_leaves_the_step():
    x, y, I, F = _undecidable_step_case()
    ad = _splice(y, [[I, F]], "adaptive", undecidable="edges")
    after = slice(F + 50, None)
    np.testing.assert_array_equal(ad[after], y[after])     # good data untouched


def test_null_needs_only_half_good_windows():
    """Frequent artifacts (bad every 3 s) must not make every segment
    undecidable. The null uses positions inside single clean stretches with
    >= step_min (1 s) of contiguous good data on each side of the gap, so
    clean stretches of ~2.7 s are enough (with artifacts every 2 s, i.e.
    1.7 s clean stretches, no null can be built and the run falls back to
    method 1). The segment itself has >1 s of clean data on each side."""
    x, y, I, F = _step_case(seed=11)
    n = y.size
    bct = np.zeros(n, bool)
    margin = int(1.3 * SF)
    for s in range(100, n - 100, 3 * SF):             # 0.3 s bad every 3 s
        if s + int(0.3 * SF) <= I - margin or s >= F + margin:
            bct[s:s + int(0.3 * SF)] = True
    st = {}
    ad = _splice(y, [[I, F]], "adaptive", bct=bct, stats=st)
    assert st["step"] == 1
    after = slice(F + 50, None)
    good_after = ~bct[after]
    # residual offset ~ slow-wave level differences between ~1.3 s windows
    assert _rms((ad[after] - x[after])[good_after]) < 25e-6


def test_level_windows_do_not_cross_other_artifacts():
    """A bad run shortly BEFORE a step must not be declared a step itself
    (its 'after' window would otherwise include the jump)."""
    x, y, I, F = _step_case(seed=12)
    bct = np.zeros(y.size, bool)
    bct[I - 150:I - 75] = True                         # 0.3 s bad, 0.3 s before the step
    st = {}
    ad = _splice(y, [[I, F]], "adaptive", bct=bct, stats=st)
    ok = ~bct
    ok[I:F] = False
    before = slice(I - 75, I)                          # good data between the two
    np.testing.assert_array_equal(ad[before], y[before])


def test_many_short_marks_fall_back_and_remove_the_step():
    """Many short per-channel bad marks (as in infant data) leave less than
    1 s of contiguous clean data around most runs: they are undecidable and
    spliced as method 1, which still removes a (spline-corrected) step."""
    x, y, I, F = _step_case(seed=13, jump=200e-6)
    rng = np.random.default_rng(0)
    bct = np.zeros(y.size, bool)
    t = 50
    while t < y.size - 50:
        t += int(rng.uniform(0.3, 1.0) * SF)          # a mark every 0.3-1 s
        if not (I - 30 < t < F + 30):
            bct[t:t + int(rng.uniform(0.02, 0.2) * SF)] = True
    st = {}
    ad = _splice(y, [[I, F]], "adaptive", bct=bct, stats=st)
    assert st["undecidable"] > 0.5 * sum(st.values())
    after = slice(F + 30, None)
    good = ~bct[after]
    assert _rms((ad[after] - x[after])[good]) < 40e-6      # the 200 uV step is removed


# ------------------------------------------------------------- max_gap
def _long_case(seed=14, length=2 * SF, level=150e-6):
    """A long corrected segment (2 s) after which the level differs (e.g. slow
    activity), with the interpolated data at yet another level."""
    x = _clean(seed=seed)
    I, F = 2000, 2000 + length
    y = x.copy()
    y[I:F] += 60e-6
    y[F:] += level
    return x, y, I, F


@pytest.mark.parametrize("method", [1, "adaptive"])
def test_long_segment_does_not_shift_the_data_after_it(method):
    x, y, I, F = _long_case()
    st = {}
    out = _splice(y, [[I, F]], method, max_gap=SF, stats=st)
    assert st["long"] == 1
    np.testing.assert_array_equal(out[:I], y[:I])          # before: untouched
    np.testing.assert_array_equal(out[F:], y[F:])          # after: untouched
    # the segment keeps its shape and meets the data on both sides
    np.testing.assert_allclose([out[I], out[F - 1]], [y[I - 1], y[F]], rtol=0, atol=1e-15)
    np.testing.assert_allclose(np.diff(out[I:F] - y[I:F], 2), 0, atol=1e-18)


@pytest.mark.parametrize("method", [1, "adaptive"])
def test_max_gap_none_keeps_the_previous_behaviour(method):
    x, y, I, F = _long_case()
    a = _splice(y, [[I, F]], method)
    b = _splice(y, [[I, F]], method, max_gap=None)
    np.testing.assert_array_equal(a, b)
    if method == 1:                                        # method 1 shifts after it
        assert not np.array_equal(a[F:], y[F:])


@pytest.mark.parametrize("method", [1, "adaptive"])
def test_short_step_still_removed_with_max_gap(method):
    """A brief jump (100 ms marked) is below max_gap: removed as before."""
    x, y, I, F = _step_case()
    st = {}
    a = _splice(y, [[I, F]], method, max_gap=SF, stats=st)
    b = _splice(y, [[I, F]], method)
    np.testing.assert_array_equal(a, b)
    assert st["long"] == 0


def test_adaptive_long_bad_run_is_not_shifted():
    """Per channel: a long run of bad samples (not corrected) is 'long' too."""
    x, y, I, F = _long_case(seed=15)
    bct = np.zeros(y.size, bool)
    bct[I:F] = True
    st = {}
    out = _splice(y, [[100, 110]], "adaptive", bct=bct, corrected=np.zeros((1, y.size), bool),
                  max_gap=SF, stats=st)
    assert st["long"] == 1
    np.testing.assert_array_equal(out[F:], y[F:])


def test_corrections_accept_splice_max_gap_from_default_configs():
    from apice.artifacts_correction import TargetPCA, SegmentSphericalSplineInterpolation
    from apice.utils import get_cfg
    for name, cls in (("correction_target_pca_config.json", TargetPCA),
                      ("correction_spline_segments_config.json", SegmentSphericalSplineInterpolation)):
        cfg = get_cfg(None, name)
        assert cfg["splice_max_gap"] == 1.0
        assert cls(**cfg).params["splice_max_gap"] == 1.0


def test_matched_windows():
    from apice.artifacts_correction import _matched_windows
    assert _matched_windows(1000, 12) == [1000, 500, 250, 125, 62, 31, 15, 12]


def test_contiguous_good_counts():
    from apice.artifacts_correction import _contiguous_good
    ok = np.array([1, 1, 0, 1, 1, 1, 0, 0, 1], bool)
    before, after = _contiguous_good(ok)
    assert before.tolist() == [0, 1, 2, 0, 1, 2, 3, 0, 0, 1]
    assert after.tolist() == [2, 1, 0, 3, 2, 1, 0, 0, 1, 0]


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        _splice_segments(np.zeros(10), np.array([[2, 4]]), np.array([0, 10]), method=7)


# ----------------------------------------------- method 1 per channel (2026-11)
def _multichannel_case(seed=0, n_ch=4, n=SF * 12):
    """Ch 0: corrected in [500, 700); ch 1: corrected in [1200, 1300) and a long
    piece [2000, 2600); ch 2, 3: never corrected. bad_if = time segments."""
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.normal(0, 1e-6, (n_ch, n)), axis=1)
    y = x.copy()
    corrected = np.zeros((n_ch, n), bool)
    for ch, (a, b, off) in [(0, (500, 700, 50e-6)), (1, (1200, 1300, -30e-6)), (1, (2000, 2600, 40e-6))]:
        corrected[ch, a:b] = True
        y[ch, a:b] += off
    bad_if = np.array([[500, 700], [1200, 1300], [2000, 2600]])
    return y, corrected, bad_if, np.array([0, n])


def test_method1_leaves_channels_not_corrected_untouched():
    """The original method 1 shifted every channel good before a boundary
    (bug); now only the channels corrected at the boundary are aligned."""
    y, corrected, bad_if, ep = _multichannel_case()
    out = _splice_segments(y, bad_if, ep, method=1, corrected=corrected, max_gap=SF)
    np.testing.assert_array_equal(out[2:], y[2:])


def test_method1_aligns_corrected_channels_and_carries_the_shift():
    y, corrected, bad_if, ep = _multichannel_case()
    st = {}
    out = _splice_segments(y, bad_if, ep, method=1, corrected=corrected, max_gap=SF, stats=st)
    for ch, bounds in [(0, (500, 700)), (1, (1200, 1300, 2000, 2600))]:
        for b in bounds:
            assert abs(out[ch, b] - out[ch, b - 1]) < 1e-15, (ch, b)
    # ch 0: data after its segment shifted by one constant (until the epoch end)
    d = out[0, 700:] - y[0, 700:]
    np.testing.assert_allclose(d, d[0], rtol=0, atol=1e-18)
    # ch 1: the long piece does not shift the data after it
    np.testing.assert_array_equal(out[1, 2600:], y[1, 2600:])
    assert st["long"] == 1


# Output of the original APICE method 1 (former splice_method='1_legacy_buggy',
# removed after validation) on the cases below: sum and max of |change| per channel.
LEGACY_REF = {
    None: dict(long=0,
               sum=[-0.00540132401441012, -0.00874760345273014, 0.00452665487421151,
                    0.00100899528890806, 0.00236636489522593],
               absmax=[2.8809136671762586e-06, 6.5256586561230298e-06, 2.1305024183124504e-06,
                       3.0906083429217316e-06, 2.4552222533462586e-06]),
    "SF": dict(long=10,
               sum=[-0.00064994666873818, -0.00219824207856852, 0.0027854147663657,
                    0.00012052362501446, 0.00085735386735344],
               absmax=[2.5205284439831450e-06, 2.9242593265800102e-06, 1.9228771818395121e-06,
                       2.2989762179275730e-06, 2.4552222533462586e-06]),
}
LEGACY_REF_SINGLE = dict(sum=-0.6054904754309105, absmax=0.00020308782031960927)


def test_method1_without_corrected_mask_equals_legacy():
    """corrected=None: every channel counts as corrected in every segment, as
    in the original (e.g. TargetPCA, which splices one channel at a time); the
    result matches the original APICE method 1."""
    rng = np.random.default_rng(3)
    n_ch, n = 5, SF * 16
    y = np.cumsum(rng.normal(0, 1e-6, (n_ch, n)), axis=1)
    bad_if = np.array([[300, 340], [800, 1300], [1300, 1310], [2500, 2900], [3600, 3640]])
    bct = np.zeros((n_ch, n), bool)
    bct[1, 1500:1600] = True
    bct[3, 2400:2500] = True
    bt = np.zeros(n, bool)
    bt[3000:3100] = True
    ep = np.array([[0, n // 2], [n // 2, n]])
    for max_gap in (None, SF):
        st = {}
        new = _splice_segments(y, bad_if, ep, bct=bct, bt=bt, method=1, max_gap=max_gap, stats=st)
        ref = LEGACY_REF[None if max_gap is None else "SF"]
        np.testing.assert_allclose((new - y).sum(axis=1), ref["sum"], rtol=1e-9, atol=1e-15)
        np.testing.assert_allclose(np.abs(new - y).max(axis=1), ref["absmax"], rtol=1e-9, atol=1e-15)
        assert st == {"long": ref["long"]}


def test_method1_single_channel_equals_legacy():
    x, y, I, F = _step_case()
    new = _splice(y, [[I, F]], 1)
    np.testing.assert_allclose((new - y).sum(), LEGACY_REF_SINGLE["sum"], rtol=1e-9)
    np.testing.assert_allclose(np.abs(new - y).max(), LEGACY_REF_SINGLE["absmax"], rtol=1e-9)


def test_legacy_splice_method_removed():
    x, y, I, F = _step_case()
    with pytest.raises(ValueError, match="splice method"):
        _splice(y, [[I, F]], "1_legacy_buggy")
