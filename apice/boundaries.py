"""Recording boundaries: discontinuities in a continuous Raw.

A boundary separates data that are not continuous in time: recordings joined
with ``mne.concatenate_raws``, or data removed (e.g. in EEGLAB). Operations
along time (filters, detection features, mask post-processing, corrections)
must not run across a boundary; see ``docs/pipeline.md`` section 1.7.

MNE marks a boundary with a zero-duration ``BAD boundary`` + ``EDGE boundary``
pair. ``raw.filter`` / ``raw.notch_filter`` split the data at annotations
starting with ``edge`` (and skip ``bad_acq_skip`` spans), and ``mne.Epochs``
with ``reject_by_annotation=True`` drops epochs over ``BAD boundary``. Other
sources spell boundaries differently (``read_raw_eeglab``: ``boundary``;
BrainVision: ``New Segment/``), which MNE does not split at.

- ``normalize_boundaries`` adds the MNE pair wherever an annotation matching
  ``BOUNDARY_PATTERNS`` marks a boundary, so that MNE and APICE see the same
  boundaries.
- ``get_segments`` returns the continuous segments, always derived from the
  annotations (nothing is stored), with the same rule MNE's filter uses.
"""

import fnmatch

import numpy as np

#: Annotation descriptions (fnmatch patterns, case insensitive) that mark a
#: boundary and are converted to MNE's ``BAD boundary`` + ``EDGE boundary``
#: pair by :func:`normalize_boundaries`. Only the onset is used: the duration
#: of a boundary annotation is not data in the recording (EEGLAB stores the
#: length of the removed data there). Boundaries at the first or last sample
#: (e.g. BrainVision's initial ``New Segment``) separate nothing and are ignored.
BOUNDARY_PATTERNS = ("boundary", "bad boundary", "edge boundary", "new segment*")

#: Annotation description prefixes (case insensitive) that delimit segments:
#: zero-duration ones are cuts, others are spans without usable data. Same as
#: the default ``skip_by_annotation`` of ``raw.filter``.
SEGMENT_SKIP = ("edge", "bad_acq_skip")

#: Detectors compute their features per segment; a window longer than a
#: segment is shortened to the segment, and segments shorter than this
#: fraction of a detector's window are not computed (no marks there).
MIN_WINDOW_FRACTION = 0.5

_BAD = "BAD boundary"
_EDGE = "EDGE boundary"


def resolve_patterns(boundaries):
    """Boundary patterns from a pipeline option: ``'auto'`` ->
    ``BOUNDARY_PATTERNS``; ``None`` -> none (no annotation is converted; MNE's
    own ``EDGE boundary`` annotations still delimit segments); a string or a
    sequence of strings -> those patterns."""
    if isinstance(boundaries, str):
        return BOUNDARY_PATTERNS if boundaries == "auto" else (boundaries,)
    if boundaries is None:
        return ()
    return tuple(boundaries)


def _matches(desc, patterns):
    d = str(desc).lower()
    return any(fnmatch.fnmatchcase(d, p.lower()) for p in patterns)


def _onset_samples(raw, onset):
    """Data sample index (0 = first sample of ``raw``) of attached onsets."""
    onset = np.asarray(onset, float)
    return np.round((onset - raw.first_time) * raw.info["sfreq"]).astype(int)


def normalize_boundaries(raw, patterns=None, verbose=True):
    """Add MNE's boundary pair wherever an annotation marks a boundary.

    Every annotation whose description matches ``patterns`` marks a boundary
    at its onset. At each such sample, a zero-duration ``BAD boundary`` and
    ``EDGE boundary`` are added unless they are already there. The original
    annotations are kept. Modifies ``raw`` in place.

    Parameters
    ----------
    raw : mne.io.BaseRaw
    patterns : sequence of str | None
        fnmatch patterns (case insensitive); ``None``: ``BOUNDARY_PATTERNS``.
        An empty sequence does nothing.
    verbose : bool

    Returns
    -------
    boundaries : ndarray of int
        Sorted data sample indices of all boundaries (cuts) in ``raw``.
    """
    patterns = BOUNDARY_PATTERNS if patterns is None else tuple(patterns)
    ann = raw.annotations
    n = raw.n_times
    found = {}          # sample -> onset (attached form) of one annotation there
    have = {}           # sample -> set of {'bad', 'edge'} already present (zero duration)
    n_outside = 0
    if len(ann) and patterns:
        samples = _onset_samples(raw, ann.onset)
        for s, onset, dur, desc in zip(samples, ann.onset, ann.duration, ann.description):
            if not _matches(desc, patterns):
                continue
            if s <= 0 or s >= n:
                n_outside += 1
                continue
            found.setdefault(int(s), onset)
            if dur == 0:
                d = str(desc).lower()
                if d == _BAD.lower():
                    have.setdefault(int(s), set()).add("bad")
                elif d == _EDGE.lower():
                    have.setdefault(int(s), set()).add("edge")
    n_added = 0
    for s, onset in sorted(found.items()):
        present = have.get(s, set())
        # same onset value as the matching annotation: same time frame
        if "bad" not in present:
            raw.annotations.append(onset, 0.0, _BAD)
            n_added += 1
        if "edge" not in present:
            raw.annotations.append(onset, 0.0, _EDGE)
            n_added += 1
    if verbose:
        msg = f"Boundaries: {len(found)} found"
        if n_added:
            msg += f", {n_added} MNE boundary annotations added"
        if n_outside:
            msg += f", {n_outside} at the first/last sample ignored"
        print(msg)
    return get_boundaries(raw)


def _skip_annotations(raw, skip):
    """(cuts, spans): zero-duration cut samples and [start, stop) spans of
    annotations whose description starts with one of ``skip``."""
    ann = raw.annotations
    cuts, spans = [], []
    if not len(ann):
        return np.array([], int), spans
    starts = _onset_samples(raw, ann.onset)
    stops = _onset_samples(raw, ann.onset + ann.duration)
    n = raw.n_times
    for s, e, desc in zip(starts, stops, ann.description):
        d = str(desc).lower()
        if not any(d.startswith(k.lower()) for k in skip):
            continue
        s, e = int(np.clip(s, 0, n)), int(np.clip(e, 0, n))
        if e > s:
            spans.append((s, e))
        elif 0 < s < n:
            cuts.append(s)
    return np.unique(np.asarray(cuts, int)), spans


def get_boundaries(raw, skip=SEGMENT_SKIP):
    """Sorted data sample indices where the data are cut (zero-duration
    annotations starting with one of ``skip``), excluding the first/last sample."""
    return _skip_annotations(raw, skip)[0]


def get_segments(raw, skip=SEGMENT_SKIP):
    """Continuous segments of ``raw``.

    Data are cut at zero-duration annotations starting with one of ``skip``
    (MNE's ``EDGE boundary``), and spans of non-zero annotations starting with
    one of ``skip`` (``BAD_ACQ_SKIP``) are left out, the same rule
    ``raw.filter`` uses with its default ``skip_by_annotation``. Run
    :func:`normalize_boundaries` first so that every boundary is an
    ``EDGE boundary``.

    Returns
    -------
    segments : ndarray of int, shape (n_segments, 2)
        ``[start, stop)`` data sample indices (0 = first sample of ``raw``,
        i.e. not counting ``first_samp``), sorted, non-empty. A recording
        without boundaries gives ``[[0, n_times]]``.
    """
    n = raw.n_times
    cuts, spans = _skip_annotations(raw, skip)
    keep = np.ones(n, bool)
    for s, e in spans:
        keep[s:e] = False
    # segment starts: data resumes after a skipped span, or a cut
    d = np.diff(np.r_[0, keep.astype(np.int8), 0])
    starts, stops = list(np.where(d == 1)[0]), list(np.where(d == -1)[0])
    segs = []
    for s, e in zip(starts, stops):
        inner = [c for c in cuts if s < c < e]
        bounds = [s, *inner, e]
        segs.extend(zip(bounds[:-1], bounds[1:]))
    return np.asarray(segs, int).reshape(-1, 2)


def _dedupe_join_annotations(raw):
    """Remove repeated zero-duration annotations (same description, same
    sample) at the boundaries: both pieces keep those at the cut when the Raw
    is cropped there and joined again."""
    ann = raw.annotations
    if not len(ann):
        return
    joins = set(get_boundaries(raw).tolist())
    samples = _onset_samples(raw, ann.onset)
    seen, drop = set(), []
    for i, (s, dur, desc) in enumerate(zip(samples, ann.duration, ann.description)):
        if dur == 0 and int(s) in joins:
            key = (int(s), str(desc))
            if key in seen:
                drop.append(i)
            seen.add(key)
    if drop:
        ann.delete(drop)


def resample_by_segment(raw, sfreq, n_jobs=None, verbose=True, **kwargs):
    """Resample each segment between boundaries separately, as EEGLAB's
    ``pop_resample`` does.

    ``raw.resample`` only splits at the pieces joined by ``concatenate_raws``
    in the current session, not at boundary annotations (EEGLAB files,
    concatenated files saved and reloaded). Here the Raw is cut at the
    boundaries (:func:`get_boundaries`; run :func:`normalize_boundaries`
    first), each piece is resampled with ``raw.resample`` and the pieces are
    joined again with ``mne.concatenate_raws``, which marks the joins with
    MNE's boundary pair. Without boundaries this is ``raw.resample``.
    Annotations spanning a boundary end up split in two at the join.

    Returns the resampled Raw (a new object when there are boundaries).
    """
    import mne

    cuts = get_boundaries(raw)
    kwargs = dict(n_jobs=n_jobs, verbose="ERROR", **kwargs)
    if not len(cuts):
        return raw.resample(sfreq, **kwargs)
    raw.load_data()
    sf = raw.info["sfreq"]
    bounds = [0, *cuts.tolist(), raw.n_times]
    pieces = []
    for s, e in zip(bounds[:-1], bounds[1:]):
        last = e == raw.n_times
        piece = raw.copy().crop(tmin=s / sf, tmax=None if last else e / sf, include_tmax=last)
        assert piece.n_times == e - s, (piece.n_times, s, e)
        pieces.append(piece.resample(sfreq, **kwargs))
    out = mne.concatenate_raws(pieces, verbose="ERROR")
    _dedupe_join_annotations(out)
    if verbose:
        print(f"Resampled {len(pieces)} segments separately to {sfreq} Hz")
    return out
