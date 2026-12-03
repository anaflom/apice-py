"""Recording boundaries: discontinuities in a continuous Raw.

A boundary separates data that are not continuous in time: recordings joined
with ``mne.concatenate_raws``, or data removed (e.g. in EEGLAB). Operations
along time (filters, detection features, mask post-processing, corrections)
must not run across a boundary; see ``docs/boundaries_plan.md``.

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

_BAD = "BAD boundary"
_EDGE = "EDGE boundary"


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
