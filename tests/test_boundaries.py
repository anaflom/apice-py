"""Recording boundaries (apice.boundaries): normalisation to MNE's pair and segments."""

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
