"""Report summaries (apice.report) and the statistics recorded in the history."""

import io
import contextlib

import mne
import numpy as np
import pytest

from apice import report as R
from apice.pipeline import preprocess_apice_default, segment_default_pipeline
from synthetic import SyntheticEEG


@pytest.fixture(scope="module")
def processed(tmp_path_factory):
    out = tmp_path_factory.mktemp("rep")
    s = SyntheticEEG(32, duration=60, seed=11)
    s.add_flat("T7")
    s.add_glitch(["Cz"], onset=10, duration=0.03)
    s.add_glitch(list(range(32)), onset=15.2, duration=0.1)
    s.add_motion("O1", onset=20, duration=1.5)
    s.add_blink(onset=30)
    raw, _ = s.build()
    raw.set_annotations(mne.Annotations(onset=np.arange(2, 58, 1.7), duration=0.0,
                                        description=(["a", "b"] * 40)[:33]))
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        r, art, summ, rep = preprocess_apice_default(
            raw, output_dir=out, file_name="syn", create_report=True, save_log=False, save_data=False,
            save_summary=True, save_cfg=False, save_report=True, n_jobs=1)
        ep, eart, evk, esumm, erep = segment_default_pipeline(
            r, {}, (-0.2, 0.8), output_dir=out / "seg", file_name="syn", save_epochs=False, save_evoked=False,
            save_report=True, save_summary=True, save_cfg=False, save_log=False, n_jobs=1, evoked_by=["a", "b"],
            artifacts=art)
    return dict(out=out, raw=r, art=art, summ=summ, rep=rep, ep=ep, eart=eart, esumm=esumm, erep=erep,
                log=log.getvalue())


def test_summaries_added_without_errors_and_first(processed):
    assert "Could not add the" not in processed["log"]
    for rep in (processed["rep"], processed["erep"]):
        assert rep._content[0].section == "APICE summary"
    titles = [c.name for c in processed["rep"]._content if c.section == "APICE summary"]
    for t in ("Overview", "Artifacts after each step", "Processing steps", "Where the rejection came from",
              "Corrections", "Bad channels", "Thresholds"):
        assert t in titles, t
    etitles = [c.name for c in processed["erep"]._content if c.section == "APICE summary"]
    for t in ("Overview", "Epochs per condition", "Rejection reasons", "Artifacts after each step",
              "Channels interpolated per epoch"):
        assert t in etitles, t
    assert (processed["out"] / "reports" / "syn-preproc-raw-report.html").exists()
    assert (processed["out"] / "seg" / "summary" / "syn-summary-epo.csv").exists()


def test_history_statistics(processed):
    art = processed["art"]
    det = [h for h in art.history if h["step"] == "detect_artifacts"]
    assert len(det) == 2 and all(h.get("detectors") and h.get("seconds") is not None for h in det)
    cor = {h["step"]: h["stats"] for h in art.history if h["step"].startswith("correct")}
    assert cor["correct_spline_segments"]["corrected_new_pct"] > 0
    assert cor["correct_spline_segments"]["BCT_after"] < cor["correct_spline_segments"]["BCT_before"]
    assert "T7" in cor["correct_spline_channels"]["channels_interpolated"]


def test_tables(processed):
    art, raw = processed["art"], processed["raw"]
    d = R.detectors_table(art)
    assert {"step", "detector", "loops", "% newly flagged"} <= set(d.columns) and len(d) > 10
    c = R.corrections_table(art)
    assert list(c["correction"]) == ["Target PCA correction", "Segment-wise spline correction",
                                     "Channel-wise spline correction"]
    b = R.bad_channels_table(raw, art)
    t7 = b[b.channel == "T7"].iloc[0]
    assert t7["bad because"] == "bad-channel detection" and t7["interpolated"] == "yes"
    thr, note = R.thresholds_table(art)
    assert len(thr) and "reused" in note
    cond = R.epochs_per_condition(processed["ep"], processed["eart"])
    assert cond["epochs"].sum() == len(processed["ep"])
    es = processed["esumm"].summary_df.set_index("step")
    assert es.loc["segmentation_GoodEpochs", "n_removed_bad"] == es.loc["segmentation_Final", "n_bad_epochs"]
    assert es.loc["segmentation_GoodEpochs", "n_good_epochs"] == es.loc["segmentation_GoodEpochs", "n_epochs"]


def test_plot_steps_labels_fit(processed):
    import matplotlib.pyplot as plt
    fig = R.plot_steps(processed["summ"].summary_df)
    fig.canvas.draw()
    fb = fig.get_window_extent()
    for ax in fig.axes:
        for lab in ax.get_xticklabels() + [ax.get_legend()]:
            bb = lab.get_window_extent()
            assert bb.x0 >= fb.x0 - 1 and bb.x1 <= fb.x1 + 1 and bb.y0 >= fb.y0 - 1
    plt.close(fig)
