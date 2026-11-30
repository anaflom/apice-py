"""Group summary across recordings (apice.group)."""

import numpy as np
import pandas as pd
import pytest

from apice import group
from apice.artifacts_structure import ArtifactsRaw
from apice.steps import save_epochs_apice, save_raw_apice
from conftest import quiet
from synthetic import SyntheticEEG


def _recording(seed, bad_times=0.0, bad_channels=(), bad_epochs=()):
    s = SyntheticEEG(32, duration=20, seed=seed)
    raw, _ = s.build()
    raw.load_data()
    art = quiet(ArtifactsRaw.from_raw, raw)
    n = art.n_samples
    art.BCT[:, :int(bad_times * n)] = True
    for c in bad_channels:
        art.BCT[c] = True
    quiet(art.define_bcbt)
    sf = raw.info["sfreq"]
    onsets = np.arange(1.0, 19.0, 1.0)
    events = np.c_[(onsets * sf).astype(int), np.zeros(len(onsets), int), np.tile([1, 2], 9)]
    ep, eart = quiet(art.segment, raw, events, {"a": 1, "b": 2}, tmin=-0.2, tmax=0.8, baseline=None,
                     preload=True, verbose="ERROR")
    quiet(eart.define_bad_epochs_manual, ep, [i in bad_epochs for i in range(len(ep))],
          rejection_reason="manual", keeppre=False)
    return raw, art, ep, eart


@pytest.fixture(scope="module")
def folders(tmp_path_factory):
    pre, seg = tmp_path_factory.mktemp("pre"), tmp_path_factory.mktemp("seg")
    specs = {"s1": dict(seed=1),
             "s2": dict(seed=2, bad_times=0.5, bad_channels=range(8)),
             "s3": dict(seed=3, bad_epochs=(0, 2, 4, 6, 8, 10, 12, 14))}  # every 'a' epoch but one
    for name, kw in specs.items():
        raw, art, ep, eart = _recording(**kw)
        quiet(save_raw_apice, raw, art, pre / f"{name}-preproc-raw.fif")
        quiet(save_epochs_apice, ep, eart, seg / f"{name}-preproc-raw-epo.fif")
    # an epochs sidecar in the preprocessing folder is ignored there
    quiet(save_epochs_apice, ep, eart, pre / "s3-preproc-raw-epo.fif")
    return pre, seg


def test_preprocessing(folders):
    pre, _ = folders
    df = quiet(group.group_summary_preprocessing, pre)
    assert list(df["recording"]) == ["s1", "s2", "s3"]
    r = df.set_index("recording")
    assert r.loc["s1", "%_bad_times"] == 0 and r.loc["s1", "flag"] == ""
    names = SyntheticEEG(32, duration=1).build()[0].ch_names
    assert r.loc["s2", "n_bad_channels"] == 8 and r.loc["s2", "bad_channels"] == ", ".join(names[:8])
    assert "bad times" in r.loc["s2", "flag"] and "bad channels" in r.loc["s2", "flag"]
    assert (pre / "group" / "group-preproc.csv").exists()
    page = (pre / "group" / "group-preproc.html").read_text(encoding="utf-8")
    assert page.count('<tr class="flagged">') == 1  # the s2 row of the all-recordings table
    assert page.split('<tr class="flagged">')[1].split("</td>")[0].strip().endswith("s2")
    assert "data:image/png;base64" in page
    # criteria can be changed or disabled
    df2 = group.group_summary_preprocessing(pre, max_bad_times=None, max_bad_channels=None, save=False)
    assert (df2["flag"] == "").all()


def test_epochs(folders):
    _, seg = folders
    df = quiet(group.group_summary_epochs, seg, min_good_epochs=5)
    r = df.set_index("recording")
    assert list(r.index) == ["s1", "s2", "s3"]
    assert r.loc["s1", "n_epochs"] == 18 and r.loc["s1", "good: a"] == 9 and r.loc["s1", "flag"] == ""
    assert r.loc["s3", "n_bad_epochs"] == 8 and r.loc["s3", "good: a"] == 1 and r.loc["s3", "good: b"] == 9
    assert r.loc["s3", "flag"] == "< 5 good epochs: a"
    assert "manual (8)" in r.loc["s3", "rejection_reasons"]
    assert (seg / "group" / "group-epochs.html").exists()
    df2 = group.group_summary_epochs(seg, min_good_epochs=None, max_bad_epochs=30, save=False)
    assert list(df2["flag"] != "") == [False, False, True]


def test_epochs_counts_from_summary(folders, tmp_path):
    """With only good epochs saved, the counts come from the recording's summary."""
    raw, art, ep, eart = _recording(4, bad_epochs=(1, 3))
    quiet(eart.remove_bad_epochs, ep)
    assert len(ep) == 16
    quiet(save_epochs_apice, ep, eart, tmp_path / "s4-preproc-raw-epo.fif")
    (tmp_path / "summary").mkdir()
    pd.DataFrame([dict(file_id="s4-preproc-raw", step="segmentation_Final", n_events=20, n_dropped_mne=2,
                       n_removed_bad=0, n_epochs=18, n_bad_epochs=2, n_good_epochs=16, **{"%_bad_epochs": 11.11})]) \
        .to_csv(tmp_path / "summary" / "s4-preproc-raw-summary-epo.csv", index=False)
    r = group.group_summary_epochs(tmp_path, save=False).iloc[0]
    assert r["n_events"] == 20 and r["n_bad_epochs"] == 2 and r["n_good_epochs"] == 16


def test_condition_of_another_task_not_flagged(tmp_path):
    """A recording without condition 'b' (another task) has it empty, not 0, and is not flagged
    for it; a condition in event_id whose epochs were all lost counts as 0."""
    raw, art, ep, eart = _recording(5)
    quiet(save_epochs_apice, ep, eart, tmp_path / "s5-preproc-raw-epo.fif")
    raw, art, ep, eart = _recording(6)
    only_a = ep["a"]
    eart_a = quiet(type(eart).from_epochs, only_a)
    only_a.event_id = {"a": 1}
    quiet(save_epochs_apice, only_a, eart_a, tmp_path / "s6-preproc-raw-epo.fif")
    raw, art, ep, eart = _recording(7)
    lost_b = ep.copy().drop(ep.events[:, 2] == 2, verbose="ERROR")  # event_id keeps 'b', no 'b' epochs
    assert "b" in lost_b.event_id
    quiet(save_epochs_apice, lost_b, quiet(type(eart).from_epochs, lost_b), tmp_path / "s7-preproc-raw-epo.fif")
    r = quiet(group.group_summary_epochs, tmp_path, min_good_epochs=5).set_index("recording")
    assert pd.isna(r.loc["s6", "good: b"]) and r.loc["s6", "good: a"] == 9 and r.loc["s6", "flag"] == ""
    assert r.loc["s7", "good: b"] == 0 and "b" in r.loc["s7", "flag"]
    assert (tmp_path / "group" / "group-epochs.html").exists()


def test_empty_folder(tmp_path):
    assert quiet(group.group_summary_preprocessing, tmp_path).empty
    assert "No recordings found" in (tmp_path / "group" / "group-preproc.html").read_text(encoding="utf-8")
