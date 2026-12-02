"""Tables and figures of the APICE reports.

Built from the artifacts objects (masks, layers, thresholds and the processing
history with its per-step statistics) and the summary tables, and added to an
``mne.Report`` by ``add_preprocessing_summary`` / ``add_epochs_summary`` (a
section placed at the top of the report).
"""

import html
import re
import textwrap

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ------------------------------------------------------------------ labels
SUMMARY_STEP_LABELS = {
    "artifacts_detection_BadElectrodes": "Bad channels",
    "artifacts_detection_Glitches": "Glitches",
    "artifacts_correction_TargetPCA": "Target PCA",
    "artifacts_detection_Artifacts": "Artifacts",
    "artifacts_correction_Segments": "Spline segments",
    "artifacts_correction_BadChannels": "Spline channels",
    "artifacts_detection_ArtifactsPostCorrection": "Artifacts after correction",
    "segmentation_Initial": "Epochs created",
    "segmentation_Final": "Corrected, bad epochs marked",
    "segmentation_GoodEpochs": "Good epochs",
}
STEP_LABELS = {
    "detect_bad_channels": "Bad-channel detection",
    "detect_glitches": "Glitch detection",
    "detect_artifacts": "Artifact detection",
    "correct_target_pca": "Target PCA correction",
    "correct_spline_segments": "Segment-wise spline correction",
    "correct_spline_channels": "Channel-wise spline correction",
    "segment": "Epoching",
    "define_bad_epochs": "Bad-epoch criteria",
    "remove_bad_epochs": "Bad epochs removed",
    "normalize": "Normalization",
}
METRIC_LABELS = {
    "%_bad_data": "bad data (channel x time)",
    "%_bad_times": "bad times",
    "%_bad_channels": "bad channels",
    "%_corrected_data": "corrected data",
    "%_bad_epochs": "bad epochs",
}
COLORS = {"%_bad_data": "#d62728", "%_bad_times": "#ff7f0e", "%_bad_channels": "#9467bd",
          "%_corrected_data": "#2ca02c", "%_bad_epochs": "#1f77b4"}
CSS = """<style>
.apice-table {border-collapse: collapse; margin: 0.4em 0 1.2em 0; font-size: 0.9em;}
.apice-table th, .apice-table td {border-bottom: 1px solid #ddd; padding: 3px 10px; text-align: left;
                                  vertical-align: top;}
.apice-table th {background: #f4f4f4;}
.apice-note {color: #555; font-size: 0.85em; margin: 0 0 1em 0;}
</style>"""


def _step_label(step):
    return STEP_LABELS.get(step, step)


def html_table(df, note=None, index=False):
    """A DataFrame as a compact HTML table (with an optional note below)."""
    out = df.to_html(index=index, border=0, classes="apice-table", na_rep="", escape=True,
                     float_format=lambda x: f"{x:.2f}")
    if note:
        out += f'<p class="apice-note">{html.escape(note)}</p>'
    return out


def _kv_table(rows):
    return html_table(pd.DataFrame(rows, columns=["", " "]))


def _pct(x):
    return f"{float(x):.1f} %"


def _secs(sf, n):
    return n / sf


def _runs(mask):
    d = np.diff(np.r_[0, np.asarray(mask, np.int8), 0])
    return np.where(d == 1)[0], np.where(d == -1)[0]


# ----------------------------------------------------------- per-step figure
def plot_steps(summary_df, metrics=("%_bad_data", "%_bad_times", "%_bad_channels", "%_corrected_data"),
               title="Artifacts after each step"):
    """Line plot of the summary metrics across the processing steps (values labelled)."""
    df = summary_df.copy()
    labels = [SUMMARY_STEP_LABELS.get(s, s) for s in df["step"]]
    x = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(9.5, 4.4), layout="constrained")
    for k, m in enumerate(metrics):
        if m not in df.columns:
            continue
        y = pd.to_numeric(df[m], errors="coerce").to_numpy(float)
        if np.all(np.isnan(y)):
            continue
        ax.plot(x, y, marker="o", color=COLORS.get(m), label=METRIC_LABELS.get(m, m))
        dy = (6, -13)[k % 2]               # labels above / below, alternating between lines
        for xi, yi in zip(x, y):
            if np.isfinite(yi) and round(yi, 1) != 0:
                ax.annotate(f"{yi:.1f}", (xi, yi), textcoords="offset points", xytext=(0, dy),
                            ha="center", fontsize=8, color=COLORS.get(m))
    ax.set_xticks(x, [textwrap.fill(lab, 14) for lab in labels], fontsize=9)
    ax.margins(x=0.06)
    ax.set_ylabel("% of the data")
    ax.set_ylim(bottom=0)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=9)
    return fig


def steps_table(summary_df, metrics=("%_bad_data", "%_bad_times", "%_bad_channels", "%_corrected_data")):
    cols = [m for m in metrics if m in summary_df.columns]
    df = summary_df[["step"] + cols].copy()
    df["step"] = [SUMMARY_STEP_LABELS.get(s, s) for s in df["step"]]
    return df.rename(columns={m: f"% {METRIC_LABELS.get(m, m)}" for m in cols})


# ------------------------------------------------------------ preprocessing
def _reference_text(art):
    refs = list(getattr(art, "reference_channels", None) or [])
    if not refs:
        return "none declared"
    act = set(c for c, a in zip(art.ch_names, getattr(art, "ref_mask", [])) if a)
    return ", ".join(f"{c} ({'flat: never marked bad nor interpolated' if c in act else 'not flat: normal channel'})"
                     for c in refs)


def overview_raw(raw, art, thresholds_mode=None):
    """Recording, result and settings of a preprocessed Raw."""
    sf = raw.info["sfreq"]
    bt = np.asarray(art.BT, bool).reshape(-1)
    st, en = _runs(bt)
    bc = [c for c, b in zip(art.ch_names, np.asarray(art.BC, bool).reshape(-1)) if b]
    rows = [
        ("Recording", f"{raw.times[-1] + 1 / sf:.1f} s, {len(raw.ch_names)} channels, {sf:g} Hz"),
        ("Bad data (channel x time) at the end", _pct(np.mean(art.BCT) * 100)),
        ("Corrected data", _pct(np.mean(art.CCT) * 100)),
        ("Bad times", f"{_pct(bt.mean() * 100)} ({bt.sum() / sf:.1f} s in {len(st)} segments)"),
        ("Bad channels at the end", ", ".join(bc) if bc else "none"),
        ("Reference channels", _reference_text(art)),
    ]
    if thresholds_mode:
        rows.append(("Thresholds after correction", thresholds_mode))
    versions = sorted({h.get("apice_version", "") for h in art.history} - {""})
    if versions:
        rows.append(("APICE version", ", ".join(versions)))
    total = sum(h.get("seconds", 0) or 0 for h in art.history)
    rows.append(("Processing time (APICE steps)", f"{total:.0f} s"))
    return _kv_table(rows)


def _drift_label(baseline, stats):
    """'0.1 Hz', or with l_freq='data' the frequency used: '0.5 Hz (from data)'."""
    l_freq = baseline.get('l_freq')
    if l_freq == 'data':
        used = stats.get('drift_l_freq')
        return f"{used:g} Hz (from data)" if used is not None else "from data"
    return f"{l_freq} Hz"


def history_table(art):
    """One row per step: what it did, duration, and the masks after it."""
    rows = []
    for h in art.history:
        st = h.get("stats", {})
        cfg = h.get("cfg") if isinstance(h.get("cfg"), dict) else {}
        extra = []
        if cfg.get("thresholds"):
            extra.append(f"thresholds: {cfg['thresholds']}")
        if h["step"].startswith("correct") and isinstance(cfg.get("baseline"), dict):
            extra.append(f"drift high-pass {_drift_label(cfg['baseline'], st)}")
        rows.append({"step": _step_label(h["step"]), "time (s)": h.get("seconds"),
                     "% bad data after": st.get("BCT_after"), "% bad times after": st.get("BT_after"),
                     "% corrected after": st.get("CCT_after"), "notes": "; ".join(extra)})
    return pd.DataFrame(rows)


def _num(v):
    if v is None:
        return np.nan
    try:
        return float(str(v).rstrip("%"))
    except ValueError:
        return np.nan


def detectors_table(art):
    """Where the rejection came from: per detection step and detector, the loops
    run, the data flagged, the newly flagged data (summed over loops) and the
    total after it (percentages of the data)."""
    rows = []
    n_det = {}
    for h in art.history:
        if not h.get("detectors"):
            continue
        n_det[h["step"]] = n_det.get(h["step"], 0) + 1
        step = _step_label(h["step"]) + (f" ({n_det[h['step']]})" if h["step"] == "detect_artifacts" else "")
        df = pd.DataFrame(h["detectors"])
        for (group, alg), g in df.groupby(["Group", "Algorithm"], sort=False):
            post = bool(g["Post Detection"].iloc[0])
            name = re.sub(r"_\d+$", "", str(alg))
            rows.append({"step": step, "group": group, "detector": name,
                         "loops": "post-detection" if post else int(pd.to_numeric(g["Loop"]).max()),
                         "% flagged (first loop)": np.nan if post else _num(g["Step Rejection (%)"].iloc[0]),
                         "% newly flagged": np.nan if post else float(np.nansum([_num(v) for v in g["New Rejection (%)"]])),
                         "% total after": np.nan if post else _num(g["Total Rejection (%)"].iloc[-1]),
                         "% marked by post-detection": _num(g["Total Rejection (%)"].iloc[-1]) if post else np.nan})
    return pd.DataFrame(rows)


def corrections_table(art):
    """What each correction did."""
    rows = []
    for h in art.history:
        if not h["step"].startswith("correct"):
            continue
        st = h.get("stats", {})
        cfg = h.get("cfg") if isinstance(h.get("cfg"), dict) else {}
        base = cfg.get("baseline")
        interp = st.get("channels_interpolated") or []
        rows.append({
            "correction": _step_label(h["step"]),
            "% data corrected": st.get("corrected_new_pct", 0.0),
            "segments": st.get("corrected_segments", 0),
            "corrected (s, all channels)": st.get("corrected_segments_s", 0.0),
            "median segment (s)": st.get("corrected_segment_median_s"),
            "channels": st.get("channels_corrected", 0),
            "channels interpolated whole": ", ".join(interp) if interp else "",
            "% bad data before -> after": f"{st.get('BCT_before', np.nan):.2f} -> {st.get('BCT_after', np.nan):.2f}",
            "% bad data recovered": st.get("recovered_pct", 0.0),
            "drift correction": (f"high-pass {_drift_label(base, st)}" if isinstance(base, dict)
                                 else ("none" if "baseline" in cfg else "")),
        })
    df = pd.DataFrame(rows)
    return df


def bad_channels_table(raw, art, reference_channels=None):
    """Channels that were bad at some step: when, how much bad data, interpolated?"""
    reference_channels = set(reference_channels or getattr(art, "reference_channels", None) or [])
    first = {}
    for h in art.history:
        for c in (h.get("stats", {}).get("bad_channels_after") or []):
            first.setdefault(c, h["step"])
    interpolated = set()
    for h in art.history:
        interpolated |= set(h.get("stats", {}).get("channels_interpolated") or [])
    manual = {c for c, b in zip(art.ch_names, np.asarray(art.BCmanual, bool).reshape(-1)) if b}
    good = {c for c, b in zip(art.ch_names, np.asarray(getattr(art, "BCgood", []), bool).reshape(-1)) if b}
    bc_end = {c for c, b in zip(art.ch_names, np.asarray(art.BC, bool).reshape(-1)) if b}
    names = [c for c in art.ch_names if c in first or c in manual or c in good or c in interpolated]
    bct = np.asarray(art.BCT, bool)
    rows = []
    for c in names:
        i = art.ch_names.index(c)
        if c in manual:
            why = "manual"
        elif c in first:
            why = ("bad-channel detection" if first[c] == "detect_bad_channels"
                   else f"too much bad data after: {_step_label(first[c]).lower()}")
        else:
            why = ""
        if c in good:
            why += ("; " if why else "") + "marked good by the user"
        rows.append({"channel": c, "bad because": why,
                     "interpolated": "yes" if c in interpolated else "",
                     "bad at the end": "yes" if c in bc_end else "",
                     "% bad samples at the end": float(bct[i].mean() * 100),
                     "reference": "yes" if c in reference_channels else ""})
    return pd.DataFrame(rows)


def thresholds_table(art):
    """Stored relative limits per detector (median and range across channels)."""
    reused = any(isinstance(h.get("cfg"), dict) and h["cfg"].get("thresholds") == "reuse" for h in art.history)
    rows = []
    for key, e in (getattr(art, "thresholds", {}) or {}).items():
        lo = np.asarray(e.get("t_l", []), float)
        up = np.asarray(e.get("t_u", []), float)

        def rng(a):
            a = a[np.isfinite(a)]
            if not a.size:
                return ""
            if a.size == 1:
                return f"{a[0]:.3g}"
            return f"{np.median(a):.3g} [{a.min():.3g}, {a.max():.3g}]"
        rows.append({"detector": key, "class": e.get("detector"), "rule": e.get("rule"),
                     "lower limit": rng(lo), "upper limit": rng(up),
                     "channels": len(e.get("ch_names") or []) or "", "computed": e.get("n_records")})
    df = pd.DataFrame(rows)
    note = ("Relative limits (Q1 - k IQR / Q3 + k IQR) set by the detections, in the units of each detector's "
            "signal; median [min, max] across channels for per-channel limits. "
            + ("The artifact detection after correction reused these limits."
               if reused else "The artifact detection after correction recomputed its limits."))
    return df, note


def manual_changes(art, sfreq):
    """User changes read from the MNE object (empty list if none)."""
    rows = []
    bcm = [c for c, b in zip(art.ch_names, np.asarray(art.BCmanual, bool).reshape(-1)) if b]
    if bcm:
        rows.append(("Manual bad channels", ", ".join(bcm)))
    bcg = [c for c, b in zip(art.ch_names, np.asarray(getattr(art, "BCgood", []), bool).reshape(-1)) if b]
    if bcg:
        rows.append(("Channels marked good", ", ".join(bcg)))
    btg = np.asarray(getattr(art, "BTgood", []), bool)
    if btg.any():
        rows.append(("Bad times marked good", f"{btg.sum() / sfreq:.2f} s"))
    for src, m in (getattr(art, "incorporated", {}) or {}).items():
        rows.append((f"Incorporated annotations '{src}'", f"{np.asarray(m).any(axis=0).sum() / sfreq:.2f} s"))
    return rows


def _move_to_top(report, section):
    """Put the items of the report section ``section`` first (``reorder`` works on
    the items; ``get_contents`` would list one entry per section)."""
    items = getattr(report, "_content", None)
    if not items:
        return
    idx = [i for i, c in enumerate(items) if getattr(c, "section", None) == section]
    cur = items
    rest = [i for i in range(len(cur)) if i not in idx]
    if idx:
        report.reorder(idx + rest)


def add_preprocessing_summary(report, raw, art, summary_df=None, reference_channels=None,
                              thresholds_mode=None, section="APICE summary"):
    """Add the preprocessing summary (overview, steps, rejection sources,
    corrections, bad channels, thresholds, manual changes) at the top of ``report``."""
    titles = []

    def add_html(body, title):
        report.add_html(CSS + body, title=title, section=section, replace=True)
        titles.append(title)

    def add_fig(fig, title):
        report.add_figure(fig, title=title, section=section, replace=True)
        plt.close(fig)
        titles.append(title)

    add_html(overview_raw(raw, art, thresholds_mode), "Overview")
    if summary_df is not None and len(summary_df):
        add_fig(plot_steps(summary_df), "Artifacts after each step")
        add_html(html_table(steps_table(summary_df)), "Artifacts after each step (table)")
    add_html(html_table(history_table(art)), "Processing steps")
    det = detectors_table(art)
    if len(det):
        add_html(html_table(det, note=(
            "Percentages of all the data (channel x time). '% flagged (first loop)': data marked by the detector "
            "in its first loop (also already marked data); '% newly flagged': data it added, over all its loops; "
            "'% total after': all bad data after it. Post-detection steps modify the marks (e.g. remove very "
            "short bad or good segments, add a margin); '% marked by post-detection': the marks they return.")),
            "Where the rejection came from")
    cor = corrections_table(art)
    if len(cor):
        add_html(html_table(cor, note=(
            "'% data corrected': samples corrected by this correction (all channels); 'segments': corrected "
            "stretches per channel; 'channels interpolated whole': channels corrected over the whole recording; "
            "'% bad data recovered': bad data that became good.")), "Corrections")
    bad = bad_channels_table(raw, art, reference_channels)
    if len(bad):
        add_html(html_table(bad), "Bad channels")
    thr, note = thresholds_table(art)
    if len(thr):
        add_html(html_table(thr, note=note), "Thresholds")
    man = manual_changes(art, raw.info["sfreq"])
    if man:
        add_html(_kv_table(man), "Changes made by the user")
    _move_to_top(report, section)


# ------------------------------------------------------------------- epochs
def epochs_counts(epochs, art):
    """Events, epochs dropped by MNE, epochs rejected / kept by APICE."""
    drop_log = list(epochs.drop_log)
    be = art.bad_epochs() if hasattr(art, "bad_epochs") else np.asarray(art.BE, bool)
    removed = sum(1 for r in drop_log if "bad epoch" in r)
    rows = [("Events", len(drop_log)),
            ("Dropped by MNE (e.g. outside the data)", sum(1 for r in drop_log if len(r) and "bad epoch" not in r)),
            ("Epochs", len(epochs) + removed),
            ("Bad epochs (APICE)", int(np.sum(be)) + removed),
            ("Good epochs", int(len(be) - np.sum(be)))]
    return _kv_table(rows)


def epochs_per_condition(epochs, art):
    be = art.bad_epochs() if hasattr(art, "bad_epochs") else np.asarray(art.BE, bool)
    inv = {v: k for k, v in epochs.event_id.items()}
    cond = np.array([inv.get(c, str(c)) for c in epochs.events[:, 2]])
    rows = []
    for c in sorted(set(cond)):
        m = cond == c
        rows.append({"condition": c, "epochs": int(m.sum()), "bad": int(be[m].sum()),
                     "good": int((~be[m]).sum()), "% bad": float(be[m].mean() * 100)})
    return pd.DataFrame(rows)


def rejection_reasons_table(art):
    """Counts of the rejection reasons, alone and in combination."""
    be = art.bad_epochs() if hasattr(art, "bad_epochs") else np.asarray(art.BE, bool)
    reasons = [r for r, b in zip(art.rejection_reasons, be) if b]
    single = pd.Series([x for r in reasons for x in r]).value_counts()
    combos = pd.Series(["+".join(sorted(r)) if r else "(none)" for r in reasons]).value_counts()
    t1 = pd.DataFrame({"reason": single.index, "bad epochs with this reason": single.values})
    t2 = pd.DataFrame({"reasons": combos.index, "bad epochs": combos.values})
    return t1, t2


def plot_interpolated_per_epoch(art):
    """Channels interpolated (corrected over the whole epoch) per epoch."""
    cct = np.asarray(art.CCT, bool)
    n = (cct.mean(axis=2) > 0.99).sum(axis=1)
    be = art.bad_epochs() if hasattr(art, "bad_epochs") else np.asarray(art.BE, bool)
    fig, ax = plt.subplots(figsize=(9, 2.8), layout="constrained")
    ax.bar(np.arange(len(n)), n, color=np.where(be, "#d62728", "#2ca02c"), width=0.9)
    ax.set_xlabel("epoch")
    ax.set_ylabel("channels interpolated")
    ax.set_title(f"Channels corrected over the whole epoch, incl. those interpolated in the continuous data "
                 f"(mean {n.mean():.1f}, max {n.max() if len(n) else 0}; red: bad epochs)", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    return fig


def add_epochs_summary(report, epochs, art, summary_df=None, section="APICE summary"):
    """Add the epochs summary (counts, conditions, rejection reasons, steps,
    interpolation per epoch) at the top of ``report``. ``epochs`` / ``art``:
    all epochs, before removing the bad ones."""
    titles = []

    def add_html(body, title):
        report.add_html(CSS + body, title=title, section=section, replace=True)
        titles.append(title)

    def add_fig(fig, title):
        report.add_figure(fig, title=title, section=section, replace=True)
        plt.close(fig)
        titles.append(title)

    add_html(epochs_counts(epochs, art), "Overview")
    cond = epochs_per_condition(epochs, art)
    if len(cond):
        add_html(html_table(cond), "Epochs per condition")
    t1, t2 = rejection_reasons_table(art)
    if len(t1):
        add_html(html_table(t1) + html_table(t2, note=(
            "'artifacts': too much bad data, bad time or bad channels in the epoch; 'distance': far from the "
            "average; 'gfp': global field power; 'manual': marked by the user.")), "Rejection reasons")
    if summary_df is not None and len(summary_df):
        metrics = ("%_bad_data", "%_bad_times", "%_bad_channels", "%_corrected_data", "%_bad_epochs")
        add_fig(plot_steps(summary_df, metrics=metrics, title="Artifacts after each step (epochs)"),
                "Artifacts after each step")
        cols = ["step", "n_events", "n_dropped_mne", "n_removed_bad", "n_epochs", "n_bad_epochs", "n_good_epochs"]
        tab = summary_df[[c for c in cols if c in summary_df.columns]].copy()
        tab["step"] = [SUMMARY_STEP_LABELS.get(s, s) for s in tab["step"]]
        add_html(html_table(tab) + html_table(steps_table(summary_df, metrics)),
                 "Artifacts after each step (table)")
    add_fig(plot_interpolated_per_epoch(art), "Channels interpolated per epoch")
    _move_to_top(report, section)
