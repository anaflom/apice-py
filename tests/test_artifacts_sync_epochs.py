"""Architecture step 3: plain MNE Epochs + ArtifactsEpochs, and the methods of
the Artifacts objects (apice.artifacts_sync_epochs, apice.epochs_rejection)."""

import warnings

import mne
import numpy as np
import pytest

from apice import EpochsAPICE, RawAPICE
from apice import artifacts_sync_epochs as SE
from apice.artifacts_structure import ArtifactsEpochs, ArtifactsRaw
from apice.steps import read_epochs_apice, save_epochs_apice
from conftest import quiet
from synthetic import SyntheticEEG

KW = dict(tmin=-0.2, tmax=0.8, baseline=None, preload=True, verbose="ERROR")


def _raw_and_events(seed=3, first_samp=0):
    s = SyntheticEEG(32, duration=40, seed=seed, first_samp=first_samp)
    s.add_flat("T8")
    s.add_glitch(["Fz", "F4"], onset=6.0, duration=0.05)
    s.add_motion("O1", onset=12.0, duration=1.2)
    s.add_glitch(list(range(32)), onset=20.3, duration=0.2)       # bad time in one epoch
    s.add_motion("Cz", onset=27.0, duration=0.6)
    raw, _ = s.build()
    sf = raw.info["sfreq"]
    onsets = np.arange(1.0, 38.0, 1.3)
    events = np.c_[(onsets * sf).astype(int) + raw.first_samp, np.zeros(len(onsets), int),
                   np.tile([1, 2], len(onsets))[:len(onsets)]]
    return raw, events


def _both(seed=3, first_samp=0):
    """The same detection and epoching through RawAPICE/EpochsAPICE and
    through plain MNE objects + Artifacts methods."""
    raw, events = _raw_and_events(seed, first_samp)
    r = quiet(RawAPICE, raw.copy())
    quiet(r.detect_bad_channels)
    quiet(r.detect_artifacts)
    ep_old = quiet(r.segment_continuous_data, events, {"a": 1, "b": 2}, epoching_kwargs=KW)

    p = raw.copy()
    art = quiet(ArtifactsRaw.from_raw, p)
    quiet(art.detect_bad_channels, p)
    quiet(art.detect_artifacts, p)
    ep, eart = quiet(art.segment, p, events, {"a": 1, "b": 2}, **KW)
    return ep_old, ep, eart


def _masks_equal(a_old, a_new):
    for k in ("BCT", "BC", "BT", "CCT", "BE"):
        np.testing.assert_array_equal(np.asarray(getattr(a_new, k), bool),
                                      np.asarray(getattr(a_old, k), bool), err_msg=k)


@pytest.mark.parametrize("first_samp", [0, 1234])
def test_segment_and_rejection_match_epochsapice(first_samp):
    ep_old, ep, eart = _both(first_samp=first_samp)
    assert isinstance(ep, mne.BaseEpochs) and not isinstance(ep, EpochsAPICE)
    assert not hasattr(ep, "artifacts")
    _masks_equal(ep_old.artifacts, eart)
    assert np.asarray(eart.BT, bool).any()

    quiet(ep_old.define_bad_epochs)
    quiet(eart.define_bad_epochs, ep)
    _masks_equal(ep_old.artifacts, eart)
    assert eart.rejection_reasons == ep_old.artifacts.rejection_reasons
    assert np.asarray(eart.BE, bool).any()
    # exported to MNE
    np.testing.assert_array_equal(ep.metadata[SE.BAD_COLUMN].to_numpy(), np.asarray(eart.BE, bool))
    assert ep.metadata[SE.REASONS_COLUMN].iloc[int(np.argmax(eart.BE))] != ""

    quiet(ep_old.remove_bad_epochs)
    quiet(eart.remove_bad_epochs, ep)
    np.testing.assert_array_equal(ep.selection, ep_old.selection)
    np.testing.assert_allclose(ep.get_data(), ep_old.get_data(), rtol=0, atol=1e-18)
    _masks_equal(ep_old.artifacts, eart)
    assert [h["step"] for h in eart.history] == ["detect_bad_channels", "detect_artifacts", "segment",
                                                 "define_bad_epochs", "remove_bad_epochs"]


def test_user_changes_to_bad_epochs_and_channels():
    _, ep, eart = _both()
    quiet(eart.define_bad_epochs, ep)
    be = np.asarray(eart.BE, bool).copy()
    i_bad, i_good = int(np.where(be)[0][0]), int(np.where(~be)[0][0])
    md = ep.metadata.copy()
    md.loc[md.index[i_bad], SE.BAD_COLUMN] = False        # "this epoch is good"
    md.loc[md.index[i_good], SE.BAD_COLUMN] = True        # "this epoch is bad"
    ep.metadata = md
    new_bad = [c for c in ep.ch_names if c not in ep.info["bads"]][0]
    ep.info["bads"] = list(ep.info["bads"]) + [new_bad]
    changes = quiet(eart.sync_from, ep)
    assert len(changes) == 3
    assert eart.BEgood[i_bad] and eart.BEmanual[i_good]
    assert "manual" in eart.rejection_reasons[i_good]
    assert eart.BCmanual[ep.ch_names.index(new_bad)]
    # re-running the criteria (keeppre=False resets BE) keeps the user's decisions
    quiet(eart.define_bad_epochs, ep)
    view = eart.bad_epochs()
    assert not view[i_bad] and view[i_good]
    np.testing.assert_array_equal(ep.metadata[SE.BAD_COLUMN].to_numpy(), view)
    n = len(ep)
    sel = ep.selection.copy()
    quiet(eart.remove_bad_epochs, ep)
    assert len(ep) == n - int(view.sum())
    assert sel[i_bad] in ep.selection and sel[i_good] not in ep.selection


def test_align_after_mne_operations():
    _, ep, eart = _both()
    ref = eart.copy()
    sub = ep.copy()
    sub.drop([0, 3, 4], verbose="ERROR")
    sub = sub[1:]                                      # select
    sub.pick([c for c in sub.ch_names if c != "Fz"])
    sub.crop(tmin=0.0, tmax=0.6)
    a = ref.copy()
    quiet(a.align_to, sub)
    keep = [i for i, s in enumerate(ep.selection) if s in sub.selection]
    chs = [ep.ch_names.index(c) for c in sub.ch_names]
    t = np.where((ep.times >= -1e-9) & (ep.times <= 0.6 + 1e-9))[0]
    np.testing.assert_array_equal(np.asarray(a.BCT, bool),
                                  np.asarray(ref.BCT, bool)[keep][:, chs][:, :, t])
    np.testing.assert_array_equal(np.asarray(a.BE, bool), np.asarray(ref.BE, bool)[keep])
    assert a.rejection_reasons == [ref.rejection_reasons[i] for i in keep]
    # decimate / resample
    dec = ep.copy().decimate(2, verbose="ERROR")
    quiet(ref.copy().align_to, dec)
    res = ep.copy().resample(100.0, verbose="ERROR")
    b = ref.copy()
    quiet(b.align_to, res)
    assert np.asarray(b.BCT).shape == (len(res), len(res.ch_names), len(res.times))


def test_align_errors_when_not_possible():
    raw, events = _raw_and_events()
    _, ep, eart = _both()
    other = mne.Epochs(raw, events[::-1][:5][::-1] * [1, 1, 1], event_id={"a": 1, "b": 2}, **KW)
    other.selection = other.selection + 1000            # epochs that were never in the masks
    with pytest.raises(SE.AlignmentError, match="not in the artifact masks"):
        eart.copy().align_to(other)
    renamed = ep.copy().rename_channels({"Cz": "XX"})
    with pytest.raises(SE.AlignmentError, match="renamed"):
        eart.copy().align_to(renamed)


def test_epochs_sidecar_roundtrip(tmp_path):
    _, ep, eart = _both()
    quiet(eart.define_bad_epochs, ep)
    md = ep.metadata.copy()
    md.loc[md.index[0], SE.BAD_COLUMN] = not md[SE.BAD_COLUMN].iloc[0]
    ep.metadata = md
    fname = tmp_path / "x-epo.fif"
    quiet(save_epochs_apice, ep, eart, fname)
    assert (tmp_path / "x-epo-apice.npz").exists()
    ep2, art2 = quiet(read_epochs_apice, fname)
    for k in ("BCT", "BC", "BT", "CCT", "BE", "BCmanual", "BCgood", "BEmanual", "BEgood"):
        np.testing.assert_array_equal(np.asarray(getattr(art2, k), bool), np.asarray(getattr(eart, k), bool),
                                      err_msg=k)
    assert art2.rejection_reasons == eart.rejection_reasons
    assert [h["step"] for h in art2.history] == [h["step"] for h in eart.history]
    assert quiet(art2.sync_from, ep2) == []


def test_epochs_without_sidecar(tmp_path):
    _, ep, eart = _both()
    quiet(eart.define_bad_epochs, ep)
    fname = tmp_path / "x-epo.fif"
    quiet(save_epochs_apice, ep, eart, fname)
    (tmp_path / "x-epo-apice.npz").unlink()
    with pytest.warns(UserWarning, match="no APICE sidecar"):
        ep2, art2 = quiet(read_epochs_apice, fname)
    np.testing.assert_array_equal(np.asarray(art2.BE, bool), eart.bad_epochs())
    assert art2.rejection_reasons == eart.rejection_reasons
    # plain MNE epochs never processed by APICE: no warning
    raw, events = _raw_and_events()
    plain = mne.Epochs(raw, events, event_id={"a": 1, "b": 2}, **KW)
    f2 = tmp_path / "plain-epo.fif"
    plain.save(f2, verbose="ERROR")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        quiet(read_epochs_apice, f2)


def test_legacy_epochsapice_export_is_read(tmp_path):
    ep_old, _, _ = _both()
    quiet(ep_old.define_bad_epochs)
    fname = tmp_path / "old-epo.fif"
    quiet(ep_old.export, fname)
    ep2, art2 = quiet(read_epochs_apice, fname)
    _masks_equal(ep_old.artifacts, art2)
    assert art2.rejection_reasons == ep_old.artifacts.rejection_reasons
    np.testing.assert_array_equal(ep2.metadata[SE.BAD_COLUMN].to_numpy(), np.asarray(ep_old.artifacts.BE, bool))


def test_normalize_and_plots():
    _, ep, eart = _both()
    quiet(eart.define_bad_epochs, ep)
    quiet(eart.normalize, ep, by_epochs="single", by_channels="all", mean_value=None)
    assert np.allclose(ep.get_data().mean(axis=(1, 2)), 0, atol=1e-12)
    import matplotlib.pyplot as plt
    for fig in (eart.plot_rejection_summary(), eart.plot_artifact_structure(),
                eart.plot_percentage_of_bad_data_across_sensors(ep)):
        plt.close(fig)
