"""Group-level summary across the recordings of an output folder.

``group_summary_preprocessing(output_dir)`` reads every raw sidecar
(``*-apice.npz``) written by ``run_preprocessing``;
``group_summary_epochs(output_dir)`` reads every epochs sidecar written by
``run_segmentation`` together with its ``-epo.fif`` file (header only, for
the events). Each returns one row per recording, with a ``flag`` column
naming what is out of range, and writes a CSV and a standalone HTML page to
``output_dir/group``.
"""

import base64
import html
import io
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from apice.report import CSS, html_table

SIDECAR_SUFFIX = "-apice.npz"
GROUP_DIR = "group"

# Defaults for the flags (None disables a criterion; 0 is a real value)
MAX_BAD_TIMES = 40.0       # % of the recording marked as bad times
MAX_BAD_CHANNELS = 20.0    # % of channels bad at the end
MIN_GOOD_EPOCHS = 10       # good epochs per condition
MAX_BAD_EPOCHS = None      # % of bad epochs


def _object_type(fname):
    with np.load(fname, allow_pickle=False) as z:
        return json.loads(str(z["meta"])).get("object_type", "raw")


def _sidecars(output_dir, object_type):
    files = sorted(Path(output_dir).glob(f"*{SIDECAR_SUFFIX}"))
    out = []
    for f in files:
        try:
            if _object_type(f) == object_type:
                out.append(f)
        except Exception as e:  # unreadable file: skip it, but say so
            print(f"Group summary: skipping {f.name} ({e})")
    return out


def _recording_name(sidecar, suffixes):
    name = sidecar.name[:-len(SIDECAR_SUFFIX)]
    for s in suffixes:
        if name.endswith(s):
            return name[:-len(s)]
    return name


def _flag(conditions):
    return "; ".join(c for c in conditions if c)


# ------------------------------------------------------------ preprocessing
def preprocessing_row(art, recording):
    """Final state of one preprocessed recording, from its artifacts."""
    bt = np.asarray(art.BT, bool).reshape(-1)
    bc = np.asarray(art.BC, bool).reshape(-1)
    interp = []
    for h in getattr(art, "history", []):
        for c in (h.get("stats") or {}).get("channels_interpolated") or []:
            if c not in interp:
                interp.append(c)
    seconds = [h.get("seconds") for h in getattr(art, "history", []) if h.get("seconds") is not None]
    return {
        "recording": recording,
        "duration_s": round(art.n_samples / art.sfreq, 1),
        "n_channels": art.n_channels,
        "%_bad_data": round(float(np.mean(art.BCT)) * 100, 2),
        "%_bad_times": round(float(bt.mean()) * 100, 2),
        "%_corrected_data": round(float(np.mean(art.CCT)) * 100, 2),
        "n_bad_channels": int(bc.sum()),
        "%_bad_channels": round(float(bc.mean()) * 100, 2),
        "bad_channels": ", ".join(c for c, b in zip(art.ch_names, bc) if b),
        "n_channels_interpolated": len(interp),
        "channels_interpolated": ", ".join(interp),
        "processing_s": round(float(np.sum(seconds)), 1) if seconds else np.nan,
    }


def flag_preprocessing(df, max_bad_times=MAX_BAD_TIMES, max_bad_channels=MAX_BAD_CHANNELS):
    flags = []
    for _, r in df.iterrows():
        flags.append(_flag([
            f"bad times > {max_bad_times:g}%" if max_bad_times is not None and r["%_bad_times"] > max_bad_times
            else "",
            f"bad channels > {max_bad_channels:g}%"
            if max_bad_channels is not None and r["%_bad_channels"] > max_bad_channels else "",
        ]))
    df = df.copy()
    df["flag"] = flags
    return df


def group_summary_preprocessing(output_dir, max_bad_times=MAX_BAD_TIMES, max_bad_channels=MAX_BAD_CHANNELS,
                                save=True, verbose=True):
    """One row per preprocessed recording in ``output_dir`` (raw sidecars).

    Flags recordings with more than ``max_bad_times`` % bad times or more than
    ``max_bad_channels`` % bad channels (None disables a criterion). With
    ``save``, writes ``group/group-preproc.csv`` and ``.html``.
    """
    from apice.artifacts_sync import read
    rows = []
    for f in _sidecars(output_dir, "raw"):
        try:
            rows.append(preprocessing_row(read(f, verbose=False), _recording_name(f, ("-preproc-raw", "_raw"))))
        except Exception as e:
            print(f"Group summary: skipping {f.name} ({e})")
    df = pd.DataFrame(rows)
    if len(df):
        df = flag_preprocessing(df, max_bad_times, max_bad_channels)
    criteria = [f"bad times > {max_bad_times:g}%" if max_bad_times is not None else "",
                f"bad channels > {max_bad_channels:g}%" if max_bad_channels is not None else ""]
    if save:
        _write(output_dir, "group-preproc", df, "APICE group summary: preprocessing",
               _figures_preprocessing(df, max_bad_times, max_bad_channels), criteria, verbose)
    return df


# ------------------------------------------------------------------- epochs
def _epochs_file(sidecar):
    return sidecar.with_name(sidecar.name[:-len(SIDECAR_SUFFIX)] + ".fif")


def epochs_row(epochs, art, recording, summary_csv=None):
    """Epoch counts of one segmented recording, overall and per condition."""
    from apice.artifacts_sync_epochs import be_view
    be = be_view(art)
    inv = {v: k for k, v in epochs.event_id.items()}
    cond = np.array([inv.get(c, str(c)) for c in epochs.events[:, 2]])
    row = {"recording": recording, "n_events": np.nan, "n_epochs": len(be), "n_bad_epochs": int(be.sum()),
           "n_good_epochs": int((~be).sum()),
           "%_bad_epochs": round(float(be.mean()) * 100, 2) if len(be) else np.nan}
    # with save_only_good_epochs the file holds only the good epochs: take the
    # counts before the removal from the recording's summary, if there is one
    if summary_csv is not None and Path(summary_csv).exists():
        s = pd.read_csv(summary_csv).set_index("step")
        if "segmentation_Final" in s.index:
            fin = s.loc["segmentation_Final"]
            row.update(n_events=int(fin["n_events"]), n_epochs=int(fin["n_epochs"]),
                       n_bad_epochs=int(fin["n_bad_epochs"]), n_good_epochs=int(fin["n_good_epochs"]),
                       **{"%_bad_epochs": float(fin["%_bad_epochs"])})
    reasons = pd.Series([x for r, b in zip(art.rejection_reasons, be) if b for x in r]).value_counts()
    row["rejection_reasons"] = ", ".join(f"{k} ({v})" for k, v in reasons.items())
    # every condition of the recording's event_id (0 if all its epochs were lost)
    good = {f"good: {c}": int(((cond == c) & ~be).sum()) for c in sorted(set(epochs.event_id) | set(cond))}
    return row, good


def flag_epochs(df, min_good_epochs=MIN_GOOD_EPOCHS, max_bad_epochs=MAX_BAD_EPOCHS):
    cols = [c for c in df.columns if c.startswith("good: ")]
    flags = []
    for _, r in df.iterrows():
        few = [c[len("good: "):] for c in cols
               if min_good_epochs is not None and pd.notna(r[c]) and r[c] < min_good_epochs]
        flags.append(_flag([
            f"< {min_good_epochs} good epochs: {', '.join(few)}" if few else "",
            f"bad epochs > {max_bad_epochs:g}%"
            if max_bad_epochs is not None and r["%_bad_epochs"] > max_bad_epochs else "",
        ]))
    df = df.copy()
    df["flag"] = flags
    return df


def group_summary_epochs(output_dir, min_good_epochs=MIN_GOOD_EPOCHS, max_bad_epochs=MAX_BAD_EPOCHS,
                         save=True, verbose=True):
    """One row per segmented recording in ``output_dir`` (epochs sidecars).

    Columns ``good: <condition>`` give the good epochs per condition. Flags
    recordings with fewer than ``min_good_epochs`` good epochs in a condition
    or more than ``max_bad_epochs`` % bad epochs (None disables a criterion).
    The conditions of a recording are those of its ``event_id`` (0 good epochs
    when all its epochs were lost); a condition the recording does not have
    (e.g. another task in the same folder) is left empty and not flagged. With
    ``save``, writes ``group/group-epochs.csv`` and ``.html``.
    """
    import mne
    from apice.artifacts_sync_epochs import read
    output_dir = Path(output_dir)
    rows = []
    for f in _sidecars(output_dir, "epochs"):
        try:
            fif = _epochs_file(f)
            epochs = mne.read_epochs(fif, preload=False, verbose="ERROR")
            art = read(f, epochs, verbose=False)
            name = fif.name[:-len(".fif")]
            summary_csv = output_dir / "summary" / f"{name[:-len('-epo')] if name.endswith('-epo') else name}" \
                                                   f"-summary-epo.csv"
            row, good = epochs_row(epochs, art, _recording_name(f, ("-preproc-raw-epo", "-epo")), summary_csv)
            rows.append({**row, **good})
        except Exception as e:
            print(f"Group summary: skipping {f.name} ({e})")
    df = pd.DataFrame(rows)
    if len(df):
        good_cols = sorted(c for c in df.columns if c.startswith("good: "))
        df[good_cols] = df[good_cols].astype("Int64")  # empty where the recording has no such condition
        df = df[[c for c in df.columns if c not in good_cols and c != "rejection_reasons"] + good_cols
                + ["rejection_reasons"]]
        df = flag_epochs(df, min_good_epochs, max_bad_epochs)
    criteria = [f"fewer than {min_good_epochs} good epochs in a condition" if min_good_epochs is not None else "",
                f"bad epochs > {max_bad_epochs:g}%" if max_bad_epochs is not None else ""]
    if save:
        _write(output_dir, "group-epochs", df, "APICE group summary: epochs",
               _figures_epochs(df, min_good_epochs), criteria, verbose)
    return df


# ------------------------------------------------------------------ figures
def _fig_to_html(fig):
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}" style="max-width:100%">'


def _height(n):
    return max(2.5, 0.28 * n + 1.2)


def _bars(ax, d, cols, labels, colors=None):
    """Grouped horizontal bars, the first column on top of each group."""
    y = np.arange(len(d))
    h = 0.8 / len(cols)
    for i, (c, lab) in enumerate(zip(cols, labels)):
        kw = dict(color=colors[i]) if colors else {}
        ax.barh(y + ((len(cols) - 1) / 2 - i) * h, d[c].astype(float).fillna(0), height=h, label=lab, **kw)
    ax.set_xlim(left=0, right=max(1.0, ax.get_xlim()[1]))
    ax.grid(axis="x", alpha=0.3)
    return y


def _red_flagged(ax, y, d):
    ax.set_yticks(y, d["recording"])
    for lab, f in zip(ax.get_yticklabels(), d["flag"]):
        if f:
            lab.set_color("#d62728")


def _figures_preprocessing(df, max_bad_times=None, max_bad_channels=None):
    import matplotlib.pyplot as plt
    if not len(df):
        return []
    d = df.iloc[::-1]  # first recording on top
    fig, axs = plt.subplots(1, 2, figsize=(11, _height(len(d))), sharey=True)
    cols = ["%_bad_times", "%_bad_data", "%_corrected_data"]
    y = _bars(axs[0], d, cols, ["bad times", "bad data", "corrected data"], ["#ff7f0e", "#d62728", "#2ca02c"])
    _bars(axs[1], d, ["%_bad_channels"], ["bad channels"], ["#9467bd"])
    for ax, lim in ((axs[0], max_bad_times), (axs[1], max_bad_channels)):
        if lim is not None:
            ax.axvline(lim, color="#d62728", ls="--", lw=1, label=f"flag above {lim:g}%")
            ax.set_xlim(right=max(ax.get_xlim()[1], lim * 1.05))
    axs[0].set_title("% of the recording")
    axs[1].set_title("% of the channels")
    _red_flagged(axs[0], y, d)
    for ax in axs:
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=4, frameon=False)
    fig.tight_layout()
    return [("Bad and corrected data per recording (flagged recordings in red)", _fig_to_html(fig))]


def _figures_epochs(df, min_good_epochs):
    import matplotlib.pyplot as plt
    cols = [c for c in df.columns if c.startswith("good: ")]
    if not len(df) or not cols:
        return []
    d = df.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, _height(len(d) * max(1, len(cols) / 2))))
    y = _bars(ax, d, cols, [c[len("good: "):] for c in cols])
    if min_good_epochs is not None:
        ax.axvline(min_good_epochs, color="#d62728", ls="--", lw=1, label=f"minimum ({min_good_epochs})")
        ax.set_xlim(right=max(ax.get_xlim()[1], min_good_epochs * 1.05))
    _red_flagged(ax, y, d)
    ax.set_xlabel("good epochs")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    fig.tight_layout()
    return [("Good epochs per condition (flagged recordings in red)", _fig_to_html(fig))]


# --------------------------------------------------------------------- page
def _describe(df):
    num = df.select_dtypes("number")
    if not len(num.columns) or len(df) < 2:
        return None
    return num.describe().loc[["mean", "std", "min", "50%", "max"]].rename(index={"50%": "median"}).round(2)


def _highlight(table, flagged):
    """Add class="flagged" to the body rows of ``table`` where ``flagged``."""
    head, body = table.split("<tbody>", 1)
    rows = body.split("<tr>")  # rows[0] is the whitespace before the first row
    for i, f in enumerate(flagged):
        if f:
            rows[i + 1] = ' class="flagged">' + rows[i + 1]
    return head + "<tbody>" + "<tr>".join(rows).replace('<tr> class="flagged">', '<tr class="flagged">')


def _write(output_dir, stem, df, title, figures, criteria, verbose):
    out = Path(output_dir) / GROUP_DIR
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{stem}.csv", index=False)
    n_flag = int((df["flag"] != "").sum()) if "flag" in df else 0
    crit = "; ".join(c for c in criteria if c) or "none"
    parts = [f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>", CSS,
             "<style>body{font-family:sans-serif;margin:1.5em;} .flagged td{background:#fdecea;}</style>",
             "</head><body>", f"<h1>{html.escape(title)}</h1>",
             f'<p class="apice-note">{html.escape(str(Path(output_dir).resolve()))} &middot; '
             f"{datetime.now():%Y-%m-%d %H:%M} &middot; {len(df)} recordings, {n_flag} flagged "
             f"(criteria: {html.escape(crit)})</p>"]
    if not len(df):
        parts.append("<p>No recordings found.</p>")
    else:
        if n_flag:
            parts += ["<h2>Flagged recordings</h2>",
                      html_table(df.loc[df["flag"] != "", ["recording", "flag"]])]
        parts += [f"<h2>{html.escape(t)}</h2>{img}" for t, img in figures]
        desc = _describe(df)
        if desc is not None:
            parts += ["<h2>Across recordings</h2>", html_table(desc, index=True)]
        parts += ["<h2>All recordings</h2>", _highlight(html_table(df), df["flag"] != "")]
    parts.append("</body></html>")
    (out / f"{stem}.html").write_text("\n".join(parts), encoding="utf-8")
    if verbose:
        print(f"Group summary: {len(df)} recordings, {n_flag} flagged -> {out / (stem + '.html')}")
