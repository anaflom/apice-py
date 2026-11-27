"""Keep an ``ArtifactsRaw`` object in step with a plain MNE Raw (architecture step 1).

APICE keeps its artifact masks in an ``ArtifactsRaw`` object next to a plain
``mne.io.Raw`` (see ``docs/architecture_notes.md``, section 3). This module

- realigns the masks after the Raw was changed with MNE (channels picked,
  dropped, reordered or added; cropped; resampled), or raises
  :class:`AlignmentError` when that is not possible (``align``);
- exports bad channels to ``info['bads']`` and bad times to ``BAD_apice``
  annotations, tagged with ``extras={'apice': True}`` (``export``);
- checks what the user removed or added among APICE's own marks since the
  last export (``sync``): a deleted or shortened ``BAD_apice`` annotation, or
  a channel removed from ``info['bads']``, becomes "this is good" (``BTgood``,
  ``BCgood``); a channel added to ``info['bads']`` goes to ``BCmanual``;
- incorporates annotations APICE did not generate, selected by a description
  pattern, into BCT, keeping or removing them from the Raw
  (``incorporate``); other annotations are never read;
- saves and reads the sidecar file ``<name>-apice.npz`` (``save`` / ``read``).
"""

import fnmatch
import json
from pathlib import Path

import numpy as np
import mne

APICE_DESCRIPTION = "BAD_apice"
LEGACY_LABELS = dict(bt="badtime", bct="artifact", cct="corrected")  # former RawAPICE.export
SIDECAR_SUFFIX = "-apice.npz"
FORMAT_VERSION = 1

CHANNEL_LAYERS = ("BCmanual", "BCgood")       # (n_channels,)


class AlignmentError(ValueError):
    """The artifact masks cannot be realigned to the data."""


# ----------------------------------------------------------------- helpers
def identity(raw):
    """What the masks of a Raw are tied to: channels, sampling and time range."""
    return dict(ch_names=list(raw.ch_names), sfreq=float(raw.info["sfreq"]),
                first_samp=int(raw.first_samp), n_times=int(raw.n_times))


def artifacts_identity(art):
    return dict(ch_names=list(art.ch_names), sfreq=float(art.sfreq),
                first_samp=int(art.first_samp), n_times=int(art.n_samples))


def is_bad_description(desc):
    """MNE's rule: annotations starting with 'bad' (any case) mark bad data."""
    return str(desc).lower().startswith("bad")


def _is_apice(extras):
    return bool(extras) and bool(extras.get("apice", False))


def _runs(mask):
    """(start, stop) of the True runs of a 1-D mask (stop exclusive)."""
    d = np.diff(np.r_[0, np.asarray(mask, dtype=np.int8), 0])
    return np.where(d == 1)[0], np.where(d == -1)[0]


def _annotation_samples(raw, onset, duration):
    """Sample indices [start, stop) of annotations attached to ``raw``.

    Attached onsets always include ``first_time`` (with or without a
    measurement date), so the start sample is round((onset - first_time) * sfreq)."""
    sf, ft, n = raw.info["sfreq"], raw.first_time, raw.n_times
    onset = np.asarray(onset, float)
    start = np.round((onset - ft) * sf).astype(int)
    stop = np.round((onset + np.asarray(duration, float) - ft) * sf).astype(int)
    return np.clip(start, 0, n), np.clip(stop, 0, n)


def _set_annotations(raw, onset, duration, description, ch_names, extras):
    """Replace all annotations; ``onset`` in attached form (first_time included)."""
    onset = np.asarray(onset, float)
    md = raw.info["meas_date"]
    if md is None:  # MNE adds first_time to onsets given without orig_time
        onset = onset - raw.first_time
    raw.set_annotations(mne.Annotations(onset, duration, description, orig_time=md,
                                        ch_names=[tuple(c) for c in ch_names],
                                        extras=[dict(e) if e else {} for e in extras]))


def _annotation_rows(raw):
    a = raw.annotations
    extras = getattr(a, "extras", None) or [{}] * len(a)
    return list(zip(a.onset, a.duration, a.description, a.ch_names, extras))


def _replace_rows(raw, rows):
    _set_annotations(raw, *zip(*rows)) if rows else _set_annotations(raw, [], [], [], [], [])


def apice_marks(raw):
    """(n_times,) samples covered by APICE's own bad-time annotations."""
    m = np.zeros(raw.n_times, bool)
    for onset, dur, desc, ach, ext in _annotation_rows(raw):
        if _is_apice(ext) and not len(ach):
            s, e = _annotation_samples(raw, [onset], [dur])
            m[int(s[0]):int(e[0])] = True
    return m


def unread_bad_annotations(raw):
    """Descriptions of annotations starting with 'bad' that APICE did not generate
    (MNE rejects on them; APICE ignores them unless they are incorporated)."""
    return sorted({str(d) for _, _, d, _, e in _annotation_rows(raw)
                   if is_bad_description(d) and not _is_apice(e) and d not in LEGACY_LABELS.values()})


def init_layers(art):
    """Add the provenance layers and the export snapshot to an ArtifactsRaw."""
    n_ch, n_t = art.n_channels, art.n_samples
    art.BCmanual = np.asarray(getattr(art, "BCmanual", np.zeros(n_ch, bool)), bool).reshape(n_ch)
    art.BCgood = np.zeros(n_ch, bool)
    art.BTgood = np.zeros(n_t, bool)
    art.incorporated = {}         # source -> (n_ch, n_t): marks taken from annotations (also in BCT)
    art.snapshot_bads = None      # info['bads'] after the last export
    art.snapshot_apice = None     # samples covered by APICE annotations after the last export
    art.thresholds = {}           # architecture step 4
    art.history = []              # steps run: step, cfg, apice_version, time


# --------------------------------------------------------------- alignment
def _time_mapper(old, new):
    """Function mapping a (..., n_old) mask to (..., n_new), or AlignmentError."""
    n_old, n_new = old["n_times"], new["n_times"]
    if old["sfreq"] == new["sfreq"]:
        off = new["first_samp"] - old["first_samp"]
        if off < 0 or off + n_new > n_old:
            raise AlignmentError(
                f"the data cover samples {new['first_samp']}-{new['first_samp'] + n_new - 1}, but the "
                f"artifact masks only {old['first_samp']}-{old['first_samp'] + n_old - 1} "
                "(data added or concatenated?); the masks cannot be realigned")
        if off == 0 and n_new == n_old:
            return lambda m: m
        return lambda m: m[..., off:off + n_new]
    # resampled: a new sample is bad if any old sample within its span is bad
    sf_o, sf_n = old["sfreq"], new["sfreq"]
    t0 = (new["first_samp"] + np.arange(n_new) - 0.5) / sf_n
    a = np.round(t0 * sf_o).astype(int) - old["first_samp"]
    b = np.round((t0 + 1 / sf_n) * sf_o).astype(int) - old["first_samp"]
    b = np.maximum(b, a + 1)
    if a[0] < -1 or b[-1] > n_old + 1:
        raise AlignmentError("after resampling, the data extend beyond the time range of the artifact "
                             "masks; the masks cannot be realigned")
    a = np.clip(a, 0, n_old - 1)
    b = np.clip(b, a + 1, n_old)

    def f(m):
        c = np.concatenate([np.zeros(m.shape[:-1] + (1,), int), np.cumsum(m, axis=-1)], axis=-1)
        return (c[..., b] - c[..., a]) > 0
    return f


def align(art, raw, verbose=True):
    """Realign ``art`` to ``raw`` after MNE operations. Returns the list of changes.

    Channels are matched by name (dropped, picked, reordered; added channels
    start as good); time by absolute sample (``first_samp``), or by time after
    resampling. Raises AlignmentError when channels were both removed and
    added (possible rename) or when the data extend beyond the masks."""
    old, new = artifacts_identity(art), identity(raw)
    if old == new:
        return []
    changes = []
    removed = [c for c in old["ch_names"] if c not in new["ch_names"]]
    added = [c for c in new["ch_names"] if c not in old["ch_names"]]
    if removed and added:
        raise AlignmentError(
            f"channels {removed} are missing and {added} are new; if channels were renamed, rename "
            "them in the artifacts too (art.ch_names) or rebuild the artifacts; cannot realign")
    tmap = _time_mapper(old, new)
    src = [old["ch_names"].index(c) if c in old["ch_names"] else -1 for c in new["ch_names"]]
    keep = np.array([i for i in src if i >= 0], int)
    pos = np.array([k for k, i in enumerate(src) if i >= 0], int)
    n_ch, n_t = len(new["ch_names"]), new["n_times"]

    def ch_time(m):          # (n_ch_old, n_t_old) -> (n_ch, n_t)
        out = np.zeros((n_ch, n_t), bool)
        out[pos] = tmap(np.asarray(m, bool)[keep])
        return out

    def ch_only(m):          # (n_ch_old, ...) -> (n_ch, ...)
        m = np.asarray(m, bool)
        out = np.zeros((n_ch,) + m.shape[1:], bool)
        out[pos] = m[keep]
        return out

    art.BCT = ch_time(art.BCT)
    art.CCT = ch_time(art.CCT)
    art.incorporated = {s: ch_time(m) for s, m in art.incorporated.items()}
    art.BT = tmap(np.asarray(art.BT, bool).reshape(1, -1))
    art.BTgood = tmap(np.asarray(art.BTgood, bool))
    if art.snapshot_apice is not None:
        art.snapshot_apice = tmap(art.snapshot_apice)
    art.BC = ch_only(art.BC)
    for k in CHANNEL_LAYERS:
        setattr(art, k, ch_only(getattr(art, k)))
    if art.snapshot_bads is not None:
        art.snapshot_bads = [c for c in art.snapshot_bads if c in new["ch_names"]]

    if removed:
        changes.append(f"channels removed: {removed}")
    if added:
        changes.append(f"channels added (marked good): {added}")
    if not removed and not added and old["ch_names"] != new["ch_names"]:
        changes.append("channels reordered")
    if old["sfreq"] != new["sfreq"]:
        changes.append(f"resampled {old['sfreq']:g} -> {new['sfreq']:g} Hz")
    elif (old["first_samp"], old["n_times"]) != (new["first_samp"], new["n_times"]):
        changes.append(f"cropped to samples {new['first_samp']}-{new['first_samp'] + n_t - 1}")
    art.ch_names = list(new["ch_names"])
    art.sfreq = new["sfreq"]
    art.first_samp = new["first_samp"]
    art.n_samples = n_t
    art.n_channels = n_ch
    art.times = raw.times.copy()
    if verbose:
        print("Artifacts realigned to the data: " + "; ".join(changes))
    return changes


def _check_aligned(art, raw):
    if artifacts_identity(art) != identity(raw):
        raise AlignmentError("the artifacts do not match the data; call align first")


# ------------------------------------------------------------------ export
def export(art, raw):
    """Write BC to ``info['bads']`` and BT to ``BAD_apice`` annotations; keep a snapshot."""
    _check_aligned(art, raw)
    rows = [r for r in _annotation_rows(raw) if not _is_apice(r[4])]
    st, en = _runs(np.asarray(art.BT, bool).reshape(-1))
    ft, sf = raw.first_time, raw.info["sfreq"]
    rows += [(ft + s / sf, (e - s) / sf, APICE_DESCRIPTION, (), {"apice": True})
             for s, e in zip(st, en)]
    _replace_rows(raw, rows)
    raw.info["bads"] = [c for c, b in zip(art.ch_names, np.asarray(art.BC, bool).reshape(-1)) if b]
    art.snapshot_bads = list(raw.info["bads"])
    art.snapshot_apice = apice_marks(raw)


# -------------------------------------------------------------------- sync
def sync(art, raw, verbose=True):
    """Check what the user changed among APICE's own marks since the last export.

    A deleted or shortened ``BAD_apice`` annotation -> ``BTgood`` ("this is
    good") over the removed samples; an APICE-tagged annotation added by hand
    -> incorporated (source 'manual'); a channel added to ``info['bads']`` ->
    ``BCmanual``; a channel removed from it -> ``BCgood`` (or out of
    ``BCmanual`` if it was manual). Other annotations are not read (see
    ``incorporate``). Returns the list of changes."""
    _check_aligned(art, raw)
    changes = []
    now = apice_marks(raw)
    if art.snapshot_apice is not None:
        removed = art.snapshot_apice & ~now
        added = now & ~art.snapshot_apice
        if removed.any():
            art.BTgood |= removed
            changes.append(f"APICE bad times removed by the user (now good): {removed.sum() / art.sfreq:.2f} s")
        if added.any():
            _add_incorporated(art, "manual", np.broadcast_to(added, art.BCT.shape))
            changes.append(f"APICE-tagged bad times added by the user (manual): {added.sum() / art.sfreq:.2f} s")
        art.snapshot_apice = now

    bads = [c for c in raw.info["bads"] if c in art.ch_names]
    before = set(art.snapshot_bads) if art.snapshot_bads is not None else set()
    for c in bads:
        if c not in before:
            i = art.ch_names.index(c)
            art.BCmanual[i], art.BCgood[i] = True, False
            changes.append(f"bad channel added: {c}")
    for c in sorted(before - set(bads)):
        i = art.ch_names.index(c)
        if art.BCmanual[i]:
            art.BCmanual[i] = False
        else:
            art.BCgood[i] = True
        changes.append(f"bad channel removed (now good): {c}")
    art.snapshot_bads = list(bads)
    if verbose:
        if changes:
            print("Changes to APICE's marks read from the MNE object: " + "; ".join(changes))
        unread = unread_bad_annotations(raw)
        if unread:
            print(f"Note: annotations {unread} start with 'bad' (MNE rejects on them) but are not "
                  "used by APICE; use incorporate_annotations to include them")
    return changes


# ------------------------------------------------------------- incorporate
def _add_incorporated(art, source, mask):
    art.BCT = np.logical_or(art.BCT, mask).astype(np.asarray(art.BCT).dtype)
    if source in art.incorporated:
        art.incorporated[source] = art.incorporated[source] | mask
    else:
        art.incorporated[source] = np.array(mask, bool)


def incorporate(art, raw, pattern, source="manual", remove=False, verbose=True):
    """Add annotations APICE did not generate to BCT.

    Parameters
    ----------
    pattern : str
        Shell-style pattern for the annotation descriptions (``fnmatch``, case
        insensitive), e.g. ``'BAD_manual*'`` or ``'my_marks'``. Whether the
        description starts with 'bad' is the user's choice: MNE rejects on such
        annotations while they are in the Raw.
    source : str
        Name under which the marks are recorded (``art.incorporated[source]``).
    remove : bool
        Remove the incorporated annotations from ``raw`` (APICE then exports the
        resulting bad times itself as ``BAD_apice``).

    Whole-channel annotations mark all channels; channel-specific ones mark
    their channels. APICE's own annotations are never matched. Incorporation is
    one-way: deleting a kept annotation later does not undo it (delete the
    resulting ``BAD_apice`` annotation or edit ``info['bads']`` instead).
    Returns the number of annotations incorporated.
    """
    _check_aligned(art, raw)
    chs = list(raw.ch_names)
    mask = np.zeros(np.shape(art.BCT), bool)
    keep_rows, n = [], 0
    for r in _annotation_rows(raw):
        onset, dur, desc, ach, ext = r
        if _is_apice(ext) or not fnmatch.fnmatch(str(desc).lower(), pattern.lower()):
            keep_rows.append(r)
            continue
        s, e = _annotation_samples(raw, [onset], [dur])
        s, e = int(s[0]), max(int(e[0]), int(s[0]) + 1)
        idx = [chs.index(c) for c in ach if c in chs] if len(ach) else list(range(len(chs)))
        mask[idx, s:e] = True
        n += 1
        if not remove:
            keep_rows.append(r)
    if n:
        _add_incorporated(art, source, mask)
        if remove:
            _replace_rows(raw, keep_rows)
    if verbose:
        print(f"Incorporated {n} annotations matching '{pattern}' as '{source}'"
              + (" (removed from the data)" if remove and n else ""))
    return n


def from_mne(raw, verbose=True, **params):
    """New ArtifactsRaw for ``raw`` from its ``info['bads']`` and APICE annotations.

    ``info['bads']`` -> ``BCmanual``. Labels of the former RawAPICE ('artifact' ->
    BCT, 'corrected' -> CCT, 'badtime' -> re-derived) are converted and removed
    from ``raw``. ``BAD_apice`` annotations found without a sidecar are kept as
    bad on all channels (their channel-time masks are lost). Other annotations
    are not read (see ``incorporate``)."""
    from apice.artifacts_structure import ArtifactsRaw
    art = ArtifactsRaw(raw, **params)
    chs = list(raw.ch_names)
    rows, legacy = [], 0
    for r in _annotation_rows(raw):
        onset, dur, desc, ach, _ = r
        if desc in (LEGACY_LABELS["bct"], LEGACY_LABELS["cct"]):
            s, e = _annotation_samples(raw, [onset], [dur])
            idx = [chs.index(c) for c in ach if c in chs] if len(ach) else list(range(len(chs)))
            target = art.BCT if desc == LEGACY_LABELS["bct"] else art.CCT
            target[idx, int(s[0]):int(e[0])] = True
            legacy += 1
        elif desc == LEGACY_LABELS["bt"]:
            legacy += 1
        else:
            rows.append(r)
    if legacy:
        _replace_rows(raw, rows)
        if verbose:
            print(f"Converted {legacy} legacy APICE annotations ('{LEGACY_LABELS['bct']}', "
                  f"'{LEGACY_LABELS['cct']}', '{LEGACY_LABELS['bt']}')")
    apice = apice_marks(raw)
    if apice.any():
        art.BCT[:, apice] = True
        if verbose:
            print(f"APICE bad times without their channel-time masks: {apice.sum() / art.sfreq:.2f} s "
                  "kept as bad on all channels")
    sync(art, raw, verbose=verbose)
    return art


# ----------------------------------------------------------------- sidecar
def sidecar_path(fname):
    """``<dir>/<name>-apice.npz`` for ``<dir>/<name>.fif`` (also ``*_raw.fif``)."""
    p = Path(fname)
    stem = p.name[:-len(".fif.gz")] if p.name.endswith(".fif.gz") else p.stem
    return p.with_name(stem + SIDECAR_SUFFIX)


def save(art, fname, overwrite=False):
    """Save ``art`` to the sidecar file ``fname`` (.npz)."""
    fname = Path(fname)
    if fname.exists() and not overwrite:
        raise FileExistsError(f"{fname} exists (use overwrite=True)")
    arrays = dict(BCT=art.BCT, CCT=art.CCT,
                  BC=np.asarray(art.BC).reshape(-1), BT=np.asarray(art.BT).reshape(-1),
                  BCmanual=art.BCmanual, BCgood=art.BCgood, BTgood=art.BTgood)
    sources = sorted(art.incorporated)
    for i, s in enumerate(sources):
        arrays[f"incorporated_{i}"] = art.incorporated[s]
    if art.snapshot_apice is not None:
        arrays["snapshot_apice"] = art.snapshot_apice
    meta = dict(format_version=FORMAT_VERSION, identity=artifacts_identity(art),
                params=art.params, incorporated=sources, snapshot_bads=art.snapshot_bads,
                thresholds=art.thresholds, history=getattr(art, "history", []),
                splice_stats=getattr(art, "splice_stats", None),
                shapes={k: list(np.shape(v)) for k, v in arrays.items()})
    packed = {k: np.packbits(np.asarray(v, bool).ravel()) for k, v in arrays.items()}
    with open(fname, "wb") as f:
        np.savez_compressed(f, meta=np.array(json.dumps(meta)), **packed)


def read(fname, raw=None, verbose=True):
    """Read a sidecar file; with ``raw``, realign to it (AlignmentError if impossible)."""
    from apice.artifacts_structure import ArtifactsRaw
    with np.load(fname, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        if meta.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"{fname}: unsupported sidecar format {meta.get('format_version')}")
        arr = {k: np.unpackbits(z[k], count=int(np.prod(s))).astype(bool).reshape(s)
               for k, s in meta["shapes"].items()}
    ide = meta["identity"]
    art = ArtifactsRaw.__new__(ArtifactsRaw)
    art.object_type = "raw"
    art.params = meta["params"]
    art.n_epochs = 1
    art.n_channels = len(ide["ch_names"])
    art.n_samples = ide["n_times"]
    art.artifacts_types_names = ["BCT", "BC", "BCmanual", "BT", "CCT"]
    art.ch_names = list(ide["ch_names"])
    art.sfreq = ide["sfreq"]
    art.first_samp = ide["first_samp"]
    art.times = np.arange(art.n_samples) / art.sfreq
    art.BCT, art.CCT = arr["BCT"], arr["CCT"]
    art.BC = arr["BC"].reshape(-1, 1)
    art.BT = arr["BT"].reshape(1, -1)
    for k in CHANNEL_LAYERS + ("BTgood",):
        setattr(art, k, arr[k])
    art.incorporated = {s: arr[f"incorporated_{i}"] for i, s in enumerate(meta["incorporated"])}
    art.snapshot_apice = arr.get("snapshot_apice")
    art.snapshot_bads = meta["snapshot_bads"]
    art.thresholds = meta.get("thresholds", {})
    art.history = meta.get("history", [])
    if meta.get("splice_stats"):
        art.splice_stats = meta["splice_stats"]
    if raw is not None:
        align(art, raw, verbose=verbose)
    return art
