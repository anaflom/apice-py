"""Review APICE's bad epochs in the MNE epochs browser and mark / unmark them.

``epochs.plot()`` alone neither shows APICE's bad epochs (APICE keeps them in
the data and flags them in ``metadata['apice_bad']``) nor reports the user's
clicks: on close MNE drops the clicked epochs (``'USER'`` in ``drop_log``).
:func:`plot` instead plots a copy that opens with APICE's bad epochs marked,
and on close writes the user's decisions back to the artifacts:

- an epoch marked in the browser and not bad for APICE -> bad, reason
  ``'manual'`` (``BEmanual``);
- an APICE bad epoch unmarked in the browser -> good (``BEgood``);
- channels marked / unmarked in the browser -> ``BCmanual`` / ``BCgood``.

The epochs passed in keep all their epochs; only ``info['bads']`` and the
``apice_bad`` / ``apice_reasons`` metadata columns are updated. The decisions
go through :func:`apice.artifacts_sync_epochs.sync`, as when the user edits
``metadata['apice_bad']`` by hand.

Pre-marking uses internals of the MNE browser (``fig.mne.bad_epochs`` and, in
the Qt browser, its colour table). Where they are missing, APICE's bad epochs
are only coloured and a click switches an epoch's state (with a warning).
"""

import warnings

import numpy as np

from apice import artifacts_sync_epochs as SE


def _default_channel_colors(epochs):
    from mne.defaults import _handle_default
    colors = _handle_default("color", None)
    return [colors.get(t, "k") for t in epochs.get_channel_types()]


def _epoch_colors(art, epochs, bad_channel_color, bad_epoch_color=None, bad_epochs=None):
    """Per-epoch, per-channel colours: channels bad only in some epochs (and, in
    the fallback, whole bad epochs) in their own colour; None if nothing to colour."""
    bc = np.asarray(art.BC, bool).reshape(art.n_epochs, art.n_channels)
    per_epoch = bc & ~SE.global_bad_channels(art)[None, :]
    colour_channels = bad_channel_color is not None and per_epoch.any()
    colour_epochs = bad_epoch_color is not None and bad_epochs is not None and np.any(bad_epochs)
    if not (colour_channels or colour_epochs):
        return None
    base = _default_channel_colors(epochs)
    out = []
    for e in range(art.n_epochs):
        if colour_epochs and bad_epochs[e]:
            out.append([bad_epoch_color] * art.n_channels)
        else:
            out.append([bad_channel_color if (colour_channels and per_epoch[e, c]) else base[c]
                        for c in range(art.n_channels)])
    return out


def _can_premark(fig):
    mne_ = getattr(fig, "mne", None)
    if mne_ is None or not isinstance(getattr(mne_, "bad_epochs", None), list):
        return False
    if hasattr(fig, "gotClosed"):     # Qt browser: also its colour table
        return getattr(mne_, "epoch_color_ref", None) is not None and hasattr(mne_, "epoch_color_bad")
    return True


def _premark(fig, positions, selection):
    fig.mne.bad_epochs = sorted(int(selection[i]) for i in positions)
    if hasattr(fig, "gotClosed") and len(positions):
        from matplotlib.colors import to_rgba_array
        fig.mne.epoch_color_ref[:, list(positions)] = to_rgba_array(fig.mne.epoch_color_bad)
        fig._redraw()


def _on_close(fig, callback):
    if hasattr(fig, "gotClosed"):     # Qt browser
        fig.gotClosed.connect(callback)
    else:                             # matplotlib browser (MNE's own close handler runs first)
        fig.canvas.mpl_connect("close_event", lambda event: callback())


def plot(art, epochs, block=True, bad_channel_color="darkorange", verbose=True, **plot_kwargs):
    """Plot ``epochs`` with APICE's bad epochs marked; read the user's changes back on close.

    Parameters
    ----------
    art : ArtifactsEpochs
        The artifacts of ``epochs``.
    epochs : mne.Epochs
        The epochs (not modified, except ``info['bads']`` and the
        ``apice_bad`` / ``apice_reasons`` metadata columns).
    block : bool, default=True
        Wait until the browser is closed. With False the changes are applied
        when the browser is closed (useful in notebooks).
    bad_channel_color : str | None, default='darkorange'
        Colour of the channels that are bad in some epochs only (channels bad
        in every epoch are in ``info['bads']`` and shown as bad channels).
        None: no colouring.
    verbose : bool, default=True
        Print the changes read back.
    **plot_kwargs
        Passed to :meth:`mne.Epochs.plot` (not ``show``, ``block``,
        ``epoch_colors``).

    Returns
    -------
    fig : the MNE browser figure. After closing, ``fig.apice_changes`` lists
        the changes applied.
    """
    from mne.viz.utils import _show_browser

    for k in ("show", "block", "epoch_colors"):
        if k in plot_kwargs:
            raise TypeError(f"plot() sets {k!r} itself")
    if not epochs.preload:
        epochs.load_data()
    # absorb pending manual edits, then a fresh export (info['bads'], metadata, snapshot)
    SE.sync(art, epochs, verbose=verbose)
    SE.export(art, epochs)
    bad0 = SE.be_view(art).copy()
    positions = np.flatnonzero(bad0)

    shown = epochs.copy()
    shown.metadata = None   # the browser does not need it; avoids copying user columns twice
    fig = shown.plot(show=False, block=False,
                     epoch_colors=_epoch_colors(art, epochs, bad_channel_color), **plot_kwargs)
    toggle = not _can_premark(fig)
    if toggle:
        warnings.warn("This MNE browser does not allow APICE to pre-mark bad epochs: APICE's bad "
                      "epochs are shown in grey and a click SWITCHES an epoch's state (a clicked "
                      "grey epoch becomes good, a clicked other epoch becomes bad).", UserWarning)
        plt_close = getattr(fig, "close", None)
        if plt_close is not None and hasattr(fig, "gotClosed"):
            fig.close()
        else:
            import matplotlib.pyplot as plt
            plt.close(fig)
        shown = epochs.copy()
        shown.metadata = None
        fig = shown.plot(show=False, block=False,
                         epoch_colors=_epoch_colors(art, epochs, bad_channel_color,
                                                    bad_epoch_color="0.6", bad_epochs=bad0),
                         **plot_kwargs)
    else:
        _premark(fig, positions, shown.selection)

    selection = np.asarray(epochs.selection, int)
    fig.apice_changes = None

    def apply():
        if fig.apice_changes is not None:   # once
            return
        clicked = ~np.isin(selection, np.asarray(shown.selection, int))   # dropped by MNE on close
        bad1 = (bad0 ^ clicked) if toggle else clicked
        if len(epochs) != len(selection) or not np.array_equal(epochs.selection, selection):
            fig.apice_changes = []
            warnings.warn("The epochs changed while the browser was open; changes not applied.",
                          UserWarning)
            return
        md = epochs.metadata.copy()
        md[SE.BAD_COLUMN] = bad1
        epochs.metadata = md
        epochs.info["bads"] = [c for c in shown.info["bads"] if c in epochs.ch_names]
        fig.apice_changes = SE.sync(art, epochs, verbose=verbose)
        SE.export(art, epochs)
        if verbose and not fig.apice_changes:
            print("No changes to APICE's marks.")

    _on_close(fig, apply)
    _show_browser(show=True, block=block, fig=fig)
    return fig
