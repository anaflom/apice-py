"""End-to-end smoke test of ``apice.pipeline.run_preprocessing`` and ``run_segmentation``.

``run_preprocessing`` catches and prints per-file exceptions, so success is
checked through its outputs, not through the absence of an exception.
"""

import mne
import numpy as np
import pandas as pd
import pytest

from apice.pipeline import run_preprocessing, run_segmentation
from apice.steps import read_epochs_apice, read_raw_apice
from synthetic import SyntheticEEG


@pytest.mark.slow
def test_run_preprocessing_smoke(tmp_path):
    s = SyntheticEEG(32, duration=40, seed=0)
    s.add_flat("T7")
    s.add_glitch(["Cz"], onset=10, duration=0.03)
    s.add_motion("O1", onset=20, duration=1.5)
    s.add_blink(onset=30)
    raw, truth = s.build()
    raw.set_annotations(mne.Annotations(onset=np.arange(2, 38, 2.0), duration=0.0,
                                        description="stim"))
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    in_dir.mkdir()
    raw.save(in_dir / "sub-01_raw.fif", verbose="ERROR")

    run_preprocessing(in_dir, out_dir, n_jobs=1, save_report=False, show_figures=False)

    out = out_dir / "sub-01_raw-preproc-raw.fif"
    logs = list((out_dir / "logs").glob("*")) if (out_dir / "logs").exists() else []
    assert out.exists(), f"no output; logs: {[p.read_text(errors='ignore')[-2000:] for p in logs]}"
    assert list((out_dir / "summary").glob("*")), "summary not written"

    assert (out_dir / "sub-01_raw-preproc-raw-apice.npz").exists(), "sidecar not written"
    pre, art = read_raw_apice(out, verbose=False)
    assert "BAD_apice" in set(pre.annotations.description) or not np.asarray(art.BT).any()
    assert pre.ch_names == raw.ch_names
    assert pre.n_times == raw.n_times
    data = pre.get_data()
    assert np.isfinite(data).all()
    bct = np.asarray(art.BCT, bool)
    cct = np.asarray(art.CCT, bool)
    # the flat channel is flagged or interpolated, and something was corrected
    t7 = pre.ch_names.index("T7")
    assert bct[t7].mean() > 0.5 or cct[t7].mean() > 0.5
    assert bct.mean() < 0.5, "most of the data should survive"
    grp = pd.read_csv(out_dir / "group" / "group-preproc.csv")
    assert list(grp["recording"]) == ["sub-01_raw"] and (out_dir / "group" / "group-preproc.html").exists()

    # segmentation of the preprocessed file (plain MNE + sidecar)
    seg_dir = tmp_path / "seg"
    run_segmentation(out_dir, seg_dir, {}, (-0.2, 0.8), processed_file_pattern="*-preproc-raw.fif",
                     n_jobs=1, save_report=False, show_figures=False)
    epo = seg_dir / "sub-01_raw-preproc-raw-epo.fif"
    logs = list((seg_dir / "logs").glob("*")) if (seg_dir / "logs").exists() else []
    assert epo.exists(), f"no epochs; logs: {[p.read_text(errors='ignore')[-2000:] for p in logs]}"
    assert (seg_dir / "sub-01_raw-preproc-raw-epo-apice.npz").exists()
    ep, eart = read_epochs_apice(epo, verbose=False)
    assert len(ep) == 18 and "apice_bad" in ep.metadata.columns
    assert np.asarray(eart.BCT).shape == (18, len(raw.ch_names), len(ep.times))
    grp = pd.read_csv(seg_dir / "group" / "group-epochs.csv")
    assert list(grp["recording"]) == ["sub-01_raw"] and grp.loc[0, "n_epochs"] == 18
    assert (seg_dir / "group" / "group-epochs.html").exists()
