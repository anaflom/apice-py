"""Marking / unmarking bad epochs in the MNE epochs browser (apice.plot_epochs).

The browser runs with the matplotlib backend without showing it; clicks are
simulated by editing ``fig.mne.bad_epochs`` / ``fig.mne.info['bads']`` (what
the browser's click handlers do) and the close event is fired by hand (Agg
does not fire it on ``plt.close``)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from apice import artifacts_sync_epochs as SE  # noqa: E402
from apice import plot_epochs as PE  # noqa: E402
from apice.artifacts_structure import ArtifactsRaw  # noqa: E402
from conftest import quiet  # noqa: E402
from test_artifacts_sync_epochs import KW, _raw_and_events  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")


@pytest.fixture(autouse=True)
def mpl_browser():
    old = mne.viz.get_browser_backend()
    mne.viz.set_browser_backend("matplotlib")
    yield
    plt.close("all")
    mne.viz.set_browser_backend(old)


def _epochs(drop=(2,)):
    raw, events = _raw_and_events()
    art = quiet(ArtifactsRaw.from_raw, raw)
    quiet(art.detect_bad_channels, raw)
    quiet(art.detect_artifacts, raw)
    ep, eart = quiet(art.segment, raw, events, {"a": 1, "b": 2}, **KW)
    quiet(eart.define_bad_epochs, ep)
    if drop:   # selection no longer 0..n-1
        ep.drop(list(drop), verbose=False)
        quiet(eart.align_to, ep)
    quiet(eart.export_to, ep)
    return ep, eart


def _close(fig):
    fig._close_event()


def test_opens_with_apice_bad_epochs_marked():
    ep, eart = _epochs()
    bad = SE.be_view(eart)
    assert bad.any() and (~bad).any()
    fig = quiet(eart.plot, ep, block=False)
    assert fig.mne.bad_epochs == sorted(ep.selection[bad].tolist())
    n = len(ep)
    _close(fig)
    assert len(ep) == n                       # nothing dropped from the user's epochs
    assert fig.apice_changes == []
    np.testing.assert_array_equal(SE.be_view(eart), bad)


def test_clicks_become_manual_decisions():
    ep, eart = _epochs()
    bad = SE.be_view(eart)
    i_bad = int(np.flatnonzero(bad)[0])       # APICE bad -> unmarked by the user
    i_good = int(np.flatnonzero(~bad)[0])     # good -> marked by the user
    ch = next(c for c in ep.ch_names if c not in ep.info["bads"])
    fig = quiet(eart.plot, ep, block=False)
    fig.mne.bad_epochs.remove(int(ep.selection[i_bad]))
    fig.mne.bad_epochs.append(int(ep.selection[i_good]))
    fig.mne.info["bads"] = fig.mne.info["bads"] + [ch]
    _close(fig)

    assert len(ep) == len(bad)
    assert eart.BEgood[i_bad] and not eart.BEmanual[i_bad]
    assert eart.BEmanual[i_good] and not eart.BEgood[i_good]
    assert "manual" in eart.rejection_reasons[i_good]
    expected = bad.copy()
    expected[i_bad], expected[i_good] = False, True
    np.testing.assert_array_equal(SE.be_view(eart), expected)
    np.testing.assert_array_equal(ep.metadata[SE.BAD_COLUMN].to_numpy(bool), expected)
    assert eart.BCmanual[eart.ch_names.index(ch)]
    assert ch in ep.info["bads"]
    assert len(fig.apice_changes) == 3


def test_decisions_survive_a_second_plot():
    ep, eart = _epochs(drop=())
    bad = SE.be_view(eart)
    i_good = int(np.flatnonzero(~bad)[0])
    fig = quiet(eart.plot, ep, block=False)
    fig.mne.bad_epochs.append(int(ep.selection[i_good]))
    _close(fig)
    fig2 = quiet(eart.plot, ep, block=False)
    assert int(ep.selection[i_good]) in fig2.mne.bad_epochs
    _close(fig2)
    assert fig2.apice_changes == []


def test_pending_metadata_edit_is_read_before_plotting():
    ep, eart = _epochs(drop=())
    bad = SE.be_view(eart)
    i_good = int(np.flatnonzero(~bad)[0])
    md = ep.metadata.copy()
    md.loc[md.index[i_good], SE.BAD_COLUMN] = True
    ep.metadata = md
    fig = quiet(eart.plot, ep, block=False)
    assert eart.BEmanual[i_good]
    assert int(ep.selection[i_good]) in fig.mne.bad_epochs
    _close(fig)


def test_fallback_switches_state(monkeypatch):
    ep, eart = _epochs()
    bad = SE.be_view(eart)
    i_bad = int(np.flatnonzero(bad)[0])
    i_good = int(np.flatnonzero(~bad)[0])
    monkeypatch.setattr(PE, "_can_premark", lambda fig: False)
    with pytest.warns(UserWarning, match="SWITCHES"):
        fig = quiet(eart.plot, ep, block=False)
    assert fig.mne.bad_epochs == []
    fig.mne.bad_epochs += [int(ep.selection[i_bad]), int(ep.selection[i_good])]
    _close(fig)
    assert eart.BEgood[i_bad] and eart.BEmanual[i_good]
    assert SE.be_view(eart)[i_good] and not SE.be_view(eart)[i_bad]


def test_epoch_colors_mark_channels_bad_in_some_epochs():
    ep, eart = _epochs(drop=())
    bc = np.zeros((eart.n_epochs, eart.n_channels, 1), bool)
    bc[3, 5] = True
    eart.BC = bc
    cols = PE._epoch_colors(eart, ep, "darkorange")
    assert cols[3][5] == "darkorange"
    assert sum(c == "darkorange" for row in cols for c in row) == 1
    assert PE._epoch_colors(eart, ep, None) is None
    bc[:, 5] = True                            # bad in every epoch: info['bads'], not coloured
    eart.BC = bc
    assert PE._epoch_colors(eart, ep, "darkorange") is None


def test_reserved_kwargs():
    ep, eart = _epochs(drop=())
    with pytest.raises(TypeError, match="show"):
        eart.plot(ep, show=False)
