"""Stored relative thresholds (architecture notes, section 4).

The relative detectors (``outliers_per_channel``: Q1 - k·IQR / Q3 + k·IQR per
channel; ``outliers_all``: the same on all channels pooled) compute their
limits from the data at every call. The detection study (2026-11, iteration
5) showed that recomputing them on corrected data lowers them (by about
3–7 %) and adds false alarms, so the limits set by the detection before
correction are kept and reused by the detection after it.

Policy, set on the artifacts object during a detection step
(``art.threshold_mode``):

- ``None``: original behaviour (compute, nothing stored; detectors called outside a step);
- ``'record'`` / ``'recompute'``: compute the limits and store them (each call
  overwrites the entry of the same detector, so with loops the last loop's
  limits are kept; ``'recompute'`` is the explicit reset);
- ``'reuse'``: use the stored limits. Where there is no matching entry
  (other detector parameters, a channel without a stored limit, e.g. a
  channel that had no usable data), the limits are computed with a warning.

Entries (``art.thresholds``, saved in the sidecar) are keyed by
``<group>/<name>[/<part>]`` and hold the detector class, a hash of its
parameters, the rule (``per_channel`` / ``all``), the channel names and the
lower / upper limits.
"""

import hashlib
import json
import warnings

import numpy as np

MODES = (None, "record", "recompute", "reuse")


def detector_key(det, part=""):
    """Identity of a detector call: key, class and a hash of its parameters."""
    params = dict(compute=getattr(det, "params_compute", {}), reject=getattr(det, "params_reject", {}))
    blob = json.dumps(params, sort_keys=True, default=str)
    key = f"{det.group_name}/{det.name}" + (f"/{part}" if part else "")
    return dict(key=key, detector=type(det).__name__,
                params_hash=hashlib.sha1(blob.encode()).hexdigest()[:12])


def _as_list(x):
    return [float(v) for v in np.asarray(x, float).ravel()]


def resolve(art, ident, rule, ch_names, t_l, t_u):
    """Limits to use for this call, according to ``art.threshold_mode``.

    Parameters
    ----------
    art : Artifacts
    ident : dict | None
        From ``detector_key``; None (e.g. an external caller) = original behaviour.
    rule : {'per_channel', 'all'}
    ch_names : list of str
        Channels of the limits (per_channel) or of the data (all).
    t_l, t_u : numpy.ndarray
        Freshly computed limits, shape (n_channels,) or (1,); NaN = not
        computable (no usable data).

    Returns
    -------
    t_l, t_u : numpy.ndarray
    """
    mode = getattr(art, "threshold_mode", None)
    if mode not in MODES:
        raise ValueError(f"threshold mode must be one of {MODES}, got {mode!r}")
    if ident is None or mode is None:
        return t_l, t_u
    store = art.thresholds
    k = ident["key"]
    if mode in ("record", "recompute"):
        prev = store.get(k)
        store[k] = dict(detector=ident["detector"], params_hash=ident["params_hash"], rule=rule,
                        ch_names=list(ch_names) if rule == "per_channel" else [],
                        t_l=_as_list(t_l), t_u=_as_list(t_u),
                        n_records=(prev["n_records"] + 1 if prev and prev.get("params_hash") == ident["params_hash"]
                                   else 1))
        return t_l, t_u

    # reuse
    rec = store.get(k)
    if rec is None or rec.get("params_hash") != ident["params_hash"] or rec.get("rule") != rule:
        why = ("no stored thresholds" if rec is None else
               "stored thresholds come from other detector parameters" if rec.get("params_hash") != ident["params_hash"]
               else "stored thresholds use another rule")
        warnings.warn(f"thresholds of '{k}': {why}; recomputed on the current data", stacklevel=4)
        return t_l, t_u
    r_l, r_u = np.asarray(rec["t_l"], float), np.asarray(rec["t_u"], float)
    if rule == "all":
        return r_l.copy(), r_u.copy()
    pos = {c: i for i, c in enumerate(rec["ch_names"])}
    out_l, out_u = np.array(t_l, float), np.array(t_u, float)
    new, unusable = [], []
    for i, c in enumerate(ch_names):
        j = pos.get(c)
        if j is None or (np.isnan(r_l[j]) and np.isnan(r_u[j])):
            if not (np.isnan(out_l[i]) and np.isnan(out_u[i])):
                (new if j is None else unusable).append(c)
            continue
        out_l[i], out_u[i] = r_l[j], r_u[j]
    if new:
        warnings.warn(f"thresholds of '{k}': no stored limits for channels {new}; recomputed on the "
                      "current data", stacklevel=4)
    if unusable:
        # expected: channels without usable data when the limits were stored (e.g. bad channels,
        # interpolated since)
        print(f"Thresholds of '{k}': channels {unusable} had no usable data when the limits were stored; "
              "their limits are computed on the current data")
    return out_l, out_u
