"""Keep an ``ArtifactsEpochs`` object in step with plain MNE Epochs (architecture step 3).

Same roles as :mod:`apice.artifacts_sync` for continuous data:

- ``align``: realign the masks after MNE operations: epochs selected or
  dropped (matched by ``epochs.selection``, the indices of the original
  events), channels picked / dropped / reordered / added, crop, decimate,
  resample; ``AlignmentError`` when impossible (epochs that were not in the
  masks, channels both removed and added).
- ``export``: channels bad in every epoch (and manual bad channels) to
  ``info['bads']``; bad epochs and their rejection reasons to the
  ``apice_bad`` / ``apice_reasons`` columns of ``epochs.metadata``. BCT, BT
  and the per-epoch bad channels stay in the artifacts / the sidecar.
- ``sync``: changes to APICE's own marks since the last export: a channel
  added to / removed from ``info['bads']`` (``BCmanual`` / ``BCgood``), an
  epoch switched in ``metadata['apice_bad']`` (``BEmanual`` / ``BEgood``).
- ``save`` / ``read``: sidecar ``<name>-apice.npz``.
"""

import json
from pathlib import Path

import numpy as np
import mne
import pandas as pd

from apice.artifacts_sync import AlignmentError, sidecar_path  # noqa: F401  (re-exported)

BAD_COLUMN = "apice_bad"
REASONS_COLUMN = "apice_reasons"
FORMAT_VERSION = 1


def identity(epochs):
    return dict(ch_names=list(epochs.ch_names), sfreq=float(epochs.info["sfreq"]),
                times=[float(epochs.times[0]), int(len(epochs.times))],
                selection=[int(i) for i in epochs.selection])


def artifacts_identity(art):
    return dict(ch_names=list(art.ch_names), sfreq=float(art.sfreq),
                times=[float(art.times[0]), int(len(art.times))],
                selection=[int(i) for i in art.selection])


def init_layers(art, epochs):
    n_ep, n_ch = art.n_epochs, art.n_channels
    art.ch_names = list(epochs.ch_names)
    art.times = np.asarray(epochs.times, float).copy()
    art.sfreq = float(epochs.info["sfreq"])
    art.selection = np.asarray(epochs.selection, int).copy()
    art.BCmanual = np.asarray(art.BCmanual, bool).reshape(n_ch)
    art.BCgood = np.zeros(n_ch, bool)
    art.BEmanual = np.zeros(n_ep, bool)
    art.BEgood = np.zeros(n_ep, bool)
    art.snapshot_bads = None
    art.snapshot_bad_epochs = None
    art.thresholds = {}
    art.history = []


def be_view(art):
    """Bad epochs with the user's decisions: (BE & ~BEgood) | BEmanual."""
    be = np.asarray(art.BE, bool).reshape(-1)
    return (be & ~art.BEgood) | art.BEmanual


# --------------------------------------------------------------- alignment
def align(art, epochs, verbose=True):
    """Realign ``art`` to ``epochs`` after MNE operations; returns the list of changes."""
    old, new = artifacts_identity(art), identity(epochs)
    if old == new:
        return []
    changes = []
    # epochs, by original event index
    if old["selection"] != new["selection"]:
        pos = {s: i for i, s in enumerate(old["selection"])}
        missing = [s for s in new["selection"] if s not in pos]
        if missing:
            raise AlignmentError(f"epochs {missing[:5]} (original event indices) are not in the artifact "
                                 "masks (epochs added or concatenated?); cannot realign")
        idx = np.array([pos[s] for s in new["selection"]], int)
        for k in ("BEmanual", "BEgood"):
            setattr(art, k, np.asarray(getattr(art, k), bool)[idx])
        if art.snapshot_bad_epochs is not None:
            art.snapshot_bad_epochs = np.asarray(art.snapshot_bad_epochs, bool)[idx]
        n_before = len(old["selection"])
        art._select_epochs(idx)
        art.selection = np.asarray(new["selection"], int)
        changes.append(f"epochs selected: {len(idx)} of {n_before}")
    # channels
    if old["ch_names"] != new["ch_names"]:
        removed = [c for c in old["ch_names"] if c not in new["ch_names"]]
        added = [c for c in new["ch_names"] if c not in old["ch_names"]]
        if removed and added:
            raise AlignmentError(f"channels {removed} are missing and {added} are new (renamed?); "
                                 "cannot realign")
        src = [old["ch_names"].index(c) if c in old["ch_names"] else -1 for c in new["ch_names"]]
        for k in ("BCgood",):
            m = np.asarray(getattr(art, k), bool)
            setattr(art, k, np.array([m[i] if i >= 0 else False for i in src], bool))
        art._select_channels(new["ch_names"])
        if art.snapshot_bads is not None:
            art.snapshot_bads = [c for c in art.snapshot_bads if c in new["ch_names"]]
        changes.append(f"channels: removed {removed}, added {added}" if (removed or added) else "channels reordered")
    # samples
    if old["sfreq"] != new["sfreq"] or old["times"] != new["times"]:
        resampled = old["sfreq"] != new["sfreq"]
        t_old = np.asarray(art.times, float)
        t_new = np.asarray(epochs.times, float)
        if t_new[0] < t_old[0] - 0.5 / old["sfreq"] or t_new[-1] > t_old[-1] + 0.5 / old["sfreq"]:
            raise AlignmentError("the epochs extend beyond the time range of the artifact masks; "
                                 "cannot realign")
        try:
            art._select_times(t_new, new["sfreq"], resampled=resampled)
        except ValueError as err:   # new times not a subset (e.g. resampled without changing sfreq)
            raise AlignmentError(f"epoch samples do not match the masks ({err})") from err
        changes.append(f"resampled to {new['sfreq']:g} Hz" if resampled else "samples cropped / decimated")
    if verbose:
        print("Epoch artifacts realigned to the data: " + "; ".join(changes))
    return changes


def _check_aligned(art, epochs):
    if artifacts_identity(art) != identity(epochs):
        raise AlignmentError("the artifacts do not match the epochs; call align first")


# ------------------------------------------------------------------ export
def global_bad_channels(art):
    bc = np.asarray(art.BC, bool)
    return np.all(bc, axis=0).reshape(-1) | np.asarray(art.BCmanual, bool).reshape(-1)


def export(art, epochs):
    """Bad channels to ``info['bads']``; bad epochs and reasons to ``epochs.metadata``."""
    _check_aligned(art, epochs)
    epochs.info["bads"] = [c for c, b in zip(art.ch_names, global_bad_channels(art)) if b]
    be = be_view(art)
    md = epochs.metadata.copy() if epochs.metadata is not None else pd.DataFrame(index=range(len(epochs)))
    md[BAD_COLUMN] = be
    md[REASONS_COLUMN] = [";".join(sorted(r)) for r in art.rejection_reasons]
    epochs.metadata = md
    art.snapshot_bads = list(epochs.info["bads"])
    art.snapshot_bad_epochs = be.copy()


# -------------------------------------------------------------------- sync
def sync(art, epochs, verbose=True):
    """Read back the changes to APICE's marks (bad channels, ``apice_bad``)."""
    _check_aligned(art, epochs)
    changes = []
    bads = [c for c in epochs.info["bads"] if c in art.ch_names]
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

    md = epochs.metadata
    if md is not None and BAD_COLUMN in md.columns and art.snapshot_bad_epochs is not None:
        now = md[BAD_COLUMN].to_numpy().astype(bool)
        snap = np.asarray(art.snapshot_bad_epochs, bool)
        to_good = snap & ~now
        to_bad = ~snap & now
        art.BEgood[to_good], art.BEmanual[to_good] = True, False
        art.BEmanual[to_bad], art.BEgood[to_bad] = True, False
        for i in np.where(to_bad)[0]:
            art.rejection_reasons[i].add("manual")
        if to_good.any():
            changes.append(f"epochs marked good by the user: {np.where(to_good)[0].tolist()}")
        if to_bad.any():
            changes.append(f"epochs marked bad by the user: {np.where(to_bad)[0].tolist()}")
        art.snapshot_bad_epochs = now
    if verbose and changes:
        print("Changes to APICE's marks read from the epochs: " + "; ".join(changes))
    return changes


def from_mne(epochs, verbose=True, **params):
    """New ArtifactsEpochs for ``epochs``: ``info['bads']`` -> ``BCmanual``;
    an ``apice_bad`` metadata column (APICE output without sidecar) -> ``BE``
    and reasons."""
    from apice.artifacts_structure import ArtifactsEpochs
    art = ArtifactsEpochs(epochs, **params)
    md = epochs.metadata
    if md is not None and BAD_COLUMN in md.columns:
        art.set_be(md[BAD_COLUMN].to_numpy().astype(bool))
        if REASONS_COLUMN in md.columns:
            art.rejection_reasons = [set(filter(None, str(r).split(";"))) if isinstance(r, str) else set()
                                     for r in md[REASONS_COLUMN]]
        art.snapshot_bad_epochs = np.asarray(art.BE, bool).copy()
    sync(art, epochs, verbose=verbose)
    return art


# ----------------------------------------------------------------- sidecar
def save(art, fname, overwrite=False):
    fname = Path(fname)
    if fname.exists() and not overwrite:
        raise FileExistsError(f"{fname} exists (use overwrite=True)")
    arrays = dict(BCT=art.BCT, CCT=art.CCT, BC=art.BC, BT=art.BT, BE=np.asarray(art.BE).reshape(-1),
                  BCmanual=art.BCmanual, BCgood=art.BCgood, BEmanual=art.BEmanual, BEgood=art.BEgood)
    if art.snapshot_bad_epochs is not None:
        arrays["snapshot_bad_epochs"] = art.snapshot_bad_epochs
    meta = dict(format_version=FORMAT_VERSION, object_type="epochs", identity=artifacts_identity(art),
                times=[float(t) for t in art.times], params=art.params,
                rejection_reasons=[sorted(r) for r in art.rejection_reasons],
                snapshot_bads=art.snapshot_bads, thresholds=art.thresholds, history=art.history,
                shapes={k: list(np.shape(v)) for k, v in arrays.items()})
    packed = {k: np.packbits(np.asarray(v, bool).ravel()) for k, v in arrays.items()}
    with open(fname, "wb") as f:
        np.savez_compressed(f, meta=np.array(json.dumps(meta)), **packed)


def read(fname, epochs=None, verbose=True):
    from apice.artifacts_structure import ArtifactsEpochs
    with np.load(fname, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        if meta.get("format_version") != FORMAT_VERSION or meta.get("object_type") != "epochs":
            raise ValueError(f"{fname}: not an APICE epochs sidecar (format {meta.get('format_version')})")
        arr = {k: np.unpackbits(z[k], count=int(np.prod(s))).astype(bool).reshape(s)
               for k, s in meta["shapes"].items()}
    ide = meta["identity"]
    art = ArtifactsEpochs.__new__(ArtifactsEpochs)
    art.object_type = "epochs"
    art.params = meta["params"]
    art.ch_names = list(ide["ch_names"])
    art.sfreq = ide["sfreq"]
    art.times = np.asarray(meta["times"], float)
    art.selection = np.asarray(ide["selection"], int)
    art.n_epochs = len(art.selection)
    art.n_channels = len(art.ch_names)
    art.n_samples = len(art.times)
    art.artifacts_types_names = ["BCT", "BC", "BCmanual", "BT", "CCT", "BE"]
    for k in ("BCT", "CCT", "BC", "BT", "BE", "BCmanual", "BCgood", "BEmanual", "BEgood"):
        setattr(art, k, arr[k])
    art.rejection_reasons = [set(r) for r in meta["rejection_reasons"]]
    art.snapshot_bads = meta["snapshot_bads"]
    art.snapshot_bad_epochs = arr.get("snapshot_bad_epochs")
    art.thresholds = meta.get("thresholds", {})
    art.history = meta.get("history", [])
    if epochs is not None:
        align(art, epochs, verbose=verbose)
    return art


# ------------------------------------------------------------ segmentation
def segment(raw, art_raw, events, event_id, reject_by_annotation=False, verbose=True, **epoching_kwargs):
    """Epoch ``raw`` and transfer its masks to the epochs.

    ``reject_by_annotation=False`` by default: the ``BAD_apice`` bad times of
    the Raw would otherwise make MNE drop the epochs at epoching; APICE marks
    them instead (bad times, then ``define_bad_epochs``) so the rejection is
    reported. Pass True to let MNE drop them.
    """
    from apice.artifacts_structure import ArtifactsEpochs
    epochs = mne.Epochs(raw, events=events, event_id=event_id,
                        reject_by_annotation=reject_by_annotation, **epoching_kwargs)
    epochs.drop_bad(verbose=False)
    epochs.load_data()
    sfreq_raw = raw.info["sfreq"]
    offsets = np.round(epochs.times * sfreq_raw).astype(int)
    onsets = epochs.events[:, 0].astype(int) - int(raw.first_samp)
    n_raw = raw.n_times
    art = ArtifactsEpochs(epochs)  # default epoch parameters (define_bcbt_epochs_config.json)
    art.BCmanual = np.asarray(art_raw.BCmanual, bool).reshape(-1).copy()
    art.BCgood = np.asarray(art_raw.BCgood, bool).copy()
    bt_raw = np.asarray(art_raw.BT, bool).reshape(1, n_raw)
    for ep in range(len(epochs)):
        idx = onsets[ep] + offsets
        if idx[0] < 0 or idx[-1] >= n_raw:
            if verbose:
                print(f"Warning: epoch {ep} samples [{idx[0]}, {idx[-1]}] are out of raw bounds "
                      f"[0, {n_raw}). Skipping artifact copy.")
            continue
        art.BCT[ep] = np.asarray(art_raw.BCT)[:, idx]
        art.CCT[ep] = np.asarray(art_raw.CCT)[:, idx]
        art.BT[ep] = bt_raw[:, idx]
        art.BC[ep] = np.asarray(art_raw.BC, bool).reshape(-1, 1)
    art.history = list(getattr(art_raw, "history", [])) + [
        dict(step="segment", cfg=dict(event_id=str(event_id), reject_by_annotation=reject_by_annotation,
                                      **{k: str(v) for k, v in epoching_kwargs.items()}))]
    export(art, epochs)
    return epochs, art


# ------------------------------------------------- former EpochsAPICE format
def read_legacy_csv(epochs, csv_path, verbose=True):
    """Artifacts of ``epochs`` from the ``-artifacts.csv`` file written by the
    former ``EpochsAPICE.export`` (rows: epoch, ch_names, description in
    artifact / corrected / badtime / badchannel / badepoch, onset, duration,
    reason). The marks are exported to ``epochs``."""
    from apice.artifacts_structure import ArtifactsEpochs
    df = pd.read_csv(csv_path)
    art = ArtifactsEpochs(epochs)
    t = np.asarray(epochs.times, float)
    dt = float(np.mean(np.diff(t)))
    pos = {ch: i for i, ch in enumerate(epochs.ch_names)}

    def span(rows):
        a = np.round((rows["onset"].to_numpy() - t[0]) / dt).astype(int)
        b = np.round((rows["onset"].to_numpy() + rows["duration"].to_numpy() - t[0]) / dt).astype(int)
        return a, b

    rows = df[df["description"] == "badchannel"]
    for ep, ch in zip(rows["epoch"].astype(int), rows["ch_names"]):
        art.BC[ep, pos[ch], :] = True
    rows = df[df["description"] == "badtime"]
    for ep, a, b in zip(rows["epoch"].astype(int), *span(rows)):
        art.BT[ep, :, a:b] = True
    for desc, target in (("artifact", art.BCT), ("corrected", art.CCT)):
        rows = df[df["description"] == desc]
        for ep, ch, a, b in zip(rows["epoch"].astype(int), rows["ch_names"], *span(rows)):
            target[ep, pos[ch], a:b] = True
    rows = df[df["description"] == "badepoch"]
    for _, row in rows.iterrows():
        ep = int(row["epoch"])
        art.BE[ep] = True
        r = row["reason"] if "reason" in df.columns else None
        art.rejection_reasons[ep] = set(str(r).split(";")) if isinstance(r, str) and r else {"unknown"}
    if verbose:
        print(f"Converted the former APICE artifacts file {csv_path}")
    export(art, epochs)
    return art
