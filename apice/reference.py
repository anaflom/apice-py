"""Recorded reference channels (e.g. ``VREF`` / ``Cz`` of EGI nets).

While the data are in their original reference, a recorded reference channel
is flat (zero): it would be marked bad by the bad-channel detection, counted
as a bad channel when bad times are derived, and possibly interpolated, which
would put a made-up signal on a channel that is zero by definition.

The reference channels are declared once on the artifacts object
(``ArtifactsRaw.from_raw(raw, reference_channels=['VREF'])``), saved in the
sidecar and carried over to the epochs. Before every step (``steps.prepare``)
APICE checks which of them are still flat in the data (``refresh``); only those
are *active* and treated specially:

- the detectors never mark them (``mask_bct``);
- their data are left out of the statistics of the relative thresholds
  (``exclude_from_stats``);
- they are not counted when bad channels and bad times are derived from BCT
  (``derive``), they are never bad channels (a manual bad mark is ignored
  while they are active), and their BCT row equals the bad times (``enforce``),
  so the bad-data percentages stay comparable across channels;
- ICA leaves them out of the fit in the original reference and re-references
  back to them when it fits in average reference (``apice.ica.clean_ica``).

After re-referencing (average reference, linked mastoids, ...) they are no
longer flat and become normal channels.
"""

import warnings

import numpy as np

# a reference channel is "flat" when its peak-to-peak range is below this (V)
FLAT_TOL = 1e-12


def _names(reference_channels):
    if reference_channels is None:
        return []
    if isinstance(reference_channels, str):
        return [reference_channels]
    return list(reference_channels)


def declare(art, reference_channels, verbose=True):
    """Set ``art.reference_channels`` (channels missing from the data are skipped with a warning)."""
    names = _names(reference_channels)
    missing = [c for c in names if c not in art.ch_names]
    if missing:
        warnings.warn(f"reference channels {missing} are not in the data; ignored", stacklevel=3)
    art.reference_channels = [c for c in names if c in art.ch_names]
    art.ref_mask = np.zeros(len(art.ch_names), bool)


def declared(art):
    return [c for c in getattr(art, "reference_channels", None) or [] if c in art.ch_names]


def mask(art):
    """Boolean mask over channels of the active (flat) reference channels."""
    m = getattr(art, "ref_mask", None)
    if m is None or len(m) != len(art.ch_names):
        return np.zeros(len(art.ch_names), bool)
    return m


def active(art):
    return [c for c, a in zip(art.ch_names, mask(art)) if a]


def _flat(inst, picks):
    if not picks:
        return np.zeros(0, bool)
    d = inst.get_data(picks=picks)
    d = d.reshape(-1, d.shape[-2], d.shape[-1]) if d.ndim == 3 else d[None]
    return np.ptp(d, axis=(0, 2)) <= FLAT_TOL


def refresh(art, inst, verbose=True):
    """Update the active reference channels from the current data; True if they changed."""
    names = declared(art)
    new = np.zeros(len(art.ch_names), bool)
    if names:
        idx = [art.ch_names.index(c) for c in names]
        picks = [inst.ch_names.index(c) for c in names if c in inst.ch_names]
        if len(picks) == len(idx):
            new[np.asarray(idx)[_flat(inst, picks)]] = True
    old = mask(art)
    art.ref_mask = new
    gone = [c for c, o, n in zip(art.ch_names, old, new) if o and not n]
    if gone and verbose:
        print(f"Reference channels {gone} are no longer flat (data re-referenced): treated as normal channels")
    return bool((old != new).any())


def suggest(art, inst, verbose=True):
    """Note channels that are exactly zero and not declared (likely the recorded reference)."""
    if declared(art) or not verbose:
        return
    try:
        d = inst.get_data()
    except Exception:
        return
    d = d.reshape(-1, d.shape[-2], d.shape[-1]) if d.ndim == 3 else d[None]
    zero = [c for c, z in zip(inst.ch_names, np.all(d == 0, axis=(0, 2))) if z]
    if zero:
        print(f"Note: channels {zero} are zero everywhere. If they are the recording reference, declare "
              "them with reference_channels so they are not marked bad (see apice.reference)")


def mask_bct(art, bct):
    """Detector output with the active reference channels unmarked (copy)."""
    m = mask(art)
    if not m.any():
        return bct
    bct = np.array(bct, copy=True)
    if bct.ndim == 2:
        bct[m, :] = False
    else:
        bct[:, m, :] = False
    return bct


def exclude_from_stats(art, data3d):
    """Set the active reference channels to NaN in (epochs, channels, times) data, in place."""
    m = mask(art)
    if m.any():
        data3d[:, m, :] = np.nan
    return data3d


def derive(func, art, bct, bc_manual, *args, **kwargs):
    """Run a BC/BT derivation (``define_bcbt_functional`` / ``_fix``) without the active
    reference channels and put their BC (False) back. ``bct`` is (channels, times) or
    (epochs, channels, times); ``kwargs`` with per-channel arrays (``bc``) are sliced too."""
    m = mask(art)
    if not m.any():
        return func(bct, *args, bc_manual=bc_manual, **kwargs)
    ch_axis = 0 if np.ndim(bct) == 2 else 1
    keep = ~m
    sub = np.compress(keep, bct, axis=ch_axis)
    bcm = None if bc_manual is None else np.asarray(bc_manual, bool).reshape(-1)[keep]
    for k in ("bc",):
        if kwargs.get(k) is not None:
            kwargs[k] = np.compress(keep, kwargs[k], axis=ch_axis)
    bc, bt, info = func(sub, *args, bc_manual=bcm, **kwargs)
    bc = np.asarray(bc, bool)
    full = np.zeros(bc.shape[:ch_axis] + (len(m),) + bc.shape[ch_axis + 1:], bool)
    if ch_axis == 0:
        full[keep] = bc
    else:
        full[:, keep] = bc
    return full, bt, info


def without_reference(art, bc):
    """BC without the active reference channels; warns about manual bad marks on them."""
    m = mask(art)
    if not m.any():
        return bc
    manual = np.asarray(getattr(art, "BCmanual", np.zeros(len(m), bool)), bool).reshape(-1)
    hit = [c for c, a, b in zip(art.ch_names, m, manual) if a and b]
    if hit:
        warnings.warn(f"reference channels {hit} are marked bad manually: ignored while they are the "
                      "flat reference", stacklevel=3)
    bc = np.array(bc, bool, copy=True)
    if bc.ndim == 1:
        bc[m] = False
    elif bc.ndim == 2:          # raw (channels, 1)
        bc[m, :] = False
    else:                       # epochs (epochs, channels, 1)
        bc[:, m, :] = False
    return bc


def enforce(art):
    """Active reference channels: never bad channels; their BCT row equals the bad times."""
    m = mask(art)
    if not m.any():
        return
    bct = art.BCT
    if np.ndim(bct) == 2:
        art.BC[m, :] = False
        bct[m, :] = np.asarray(art.BT, bool).reshape(1, -1)
    else:
        art.BC[:, m, :] = False
        bct[:, m, :] = np.asarray(art.BT, bool)[:, 0:1, :]
