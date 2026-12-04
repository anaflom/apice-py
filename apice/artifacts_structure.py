"""Artifact mask structures and visualization helpers.

This module defines utility functions and container classes used to represent
bad-channel, bad-time, bad-epoch, and corrected-data masks for raw and epoched
EEG data.
"""

# %% LIBRARIES

# Import necessary modules
import copy
import mne  
import warnings
import numpy as np 
from prettytable import PrettyTable 

# Import specific modules from your project's modules
from apice import reference as _ref
from apice.utils import (get_data_size, include_short_bad_segments, reject_short_good_segments, mask_bad_segments, get_cfg)


# %% FUNCTIONS

def define_bcbt_fix(bct, thresh_bad_times, thresh_bad_channels, bc=None, bt=None, bc_manual=None):
    """Infer bad-channel and bad-time masks from bad-channel-time data.

    Parameters
    ----------
    bct : numpy.ndarray
        Bad-channel-time mask with shape ``(n_channels, n_samples)`` for raw
        data or ``(n_epochs, n_channels, n_samples)`` for epochs.
    thresh_bad_times : list of float
        Per-cycle threshold for rejecting channels based on bad-time
        proportion.
    thresh_bad_channels : list of float
        Per-cycle threshold for rejecting time samples based on bad-channel
        proportion.
    bc : numpy.ndarray | None, default=None
        Initial bad-channel mask.
    bt : numpy.ndarray | None, default=None
        Initial bad-time mask.
    bc_manual : numpy.ndarray | None, default=None
        Manual bad-channel flags to force in the final mask.

    Returns
    -------
    bc : numpy.ndarray
        Updated bad-channel mask.
    bt : numpy.ndarray
        Updated bad-time mask.
    bcbt : numpy.ndarray
        Combined bad data mask generated from ``bc`` and ``bt``.
    """
    
    if len(bct.shape) == 2:
        n_epochs = 1
        n_channels = np.shape(bct)[0]
        n_samples = np.shape(bct)[1]
    if len(bct.shape) == 3:
        n_epochs = np.shape(bct)[0]
        n_channels = np.shape(bct)[1]
        n_samples = np.shape(bct)[2]
       
    if len(bct.shape) == 2:
        bct = np.transpose(np.expand_dims(bct, axis=2), (2, 0, 1))
        dimension_added_bct = True
    else: 
        dimension_added_bct = False
 
    thresh_bad_channels_all = thresh_bad_channels.copy()
    
    if len(np.unique(np.asarray([len(thresh_bad_times), len(thresh_bad_channels), len(thresh_bad_channels_all)])))>1:
        raise Exception("thresh_bad_times and thresh_bad_channels must have the same size")
    n_cycle = len(thresh_bad_times)

    if bc is None:
        bc = np.full((n_epochs, n_channels, 1), False)
    if bt is None:
        bt = np.full((n_epochs, 1, n_samples), False)
    if bc_manual is None:
        bc_manual = np.full((n_channels), False)
    bcbt = np.full((n_epochs, n_channels, n_samples), False)
    bcbt[np.tile(bc, [1, 1, n_samples])] = True
    bcbt[np.tile(bt, [1, n_channels, 1])] = True

    for i in np.arange(n_cycle):

        thresh_bad_times_i = thresh_bad_times[i]
        thresh_bad_channels_i = thresh_bad_channels[i]
                
        for ep in np.arange(n_epochs):
            
            bct_ep = bct[ep, :, :].copy()
            bc_ep = bc[ep, :, :].copy()
            bt_ep = bt[ep, :, :].copy()
            
            # Define bad times based on the proportion of bad channels per sample
            # Exclude already-bad channels (BC) from both numerator and denominator
            bct_ep_ = bct_ep.copy()
            bct_ep_[np.tile(bc_ep, [1, n_samples])] = False
            n_bad_channels = np.sum(bct_ep_*1, axis=0)
            if np.sum(~bc_ep*1) == 0:
                p_bad_channels = np.zeros_like(n_bad_channels)
            else:
                p_bad_channels = n_bad_channels / np.tile(np.sum(~bc_ep*1), [1, n_samples])

            # Define bad channels based on the proportion of bad times per channel
            # Exclude already-bad times (BT) from both numerator and denominator
            bct_ep_ = bct_ep.copy()
            bct_ep_[np.tile(bt_ep, [n_channels, 1])] = False
            n_bad_samples = np.sum(bct_ep_*1, axis=1)
            if np.sum(~bt_ep*1) == 0:
                p_bad_samples = np.zeros_like(n_bad_samples)
            else:
                p_bad_samples = np.divide(n_bad_samples, np.tile(np.sum(~bt_ep*1), [n_channels]))

            # Reject bad data
            bt[ep, :, :] = bt[ep, :, :].copy() | (p_bad_channels > thresh_bad_times_i)
            bc[ep, :, :] = bc[ep, :, :].copy() | bc_manual[:, np.newaxis]
            bc[ep, :, :] = bc[ep, :, :].copy() | np.reshape((p_bad_samples > thresh_bad_channels_i), [n_channels, 1])

        # Test if the definition changes
        bcbt_old = bcbt.copy()
        bcbt[np.tile(bc, [1, 1, n_samples])] = True
        bcbt[np.tile(bt, [1, n_channels, 1])] = True
        change_in_def = np.not_equal(bcbt_old, bcbt)
        print('Cycle ', str(i),
              ': new rejected data ', np.round(np.sum(change_in_def) / np.size(change_in_def) * 100, 2), '%')

    if dimension_added_bct:
        bt = np.squeeze(np.transpose(bt, (1, 2, 0)), axis=2)
        bc = np.squeeze(np.transpose(bc, (1, 2, 0)), axis=2)

    return bc, bt, bcbt


def define_bcbt_functional(bct, thresh_bad_times, thresh_bad_channels, bc_manual=None, max_iter=100):
    """Infer bad-channel and bad-time masks via fixed-point iteration.

    This is an alternative to :func:`define_bcbt` that uses a **single
    threshold** per direction and iterates until the BC and BT masks stop
    changing (fixed point).  At convergence the following invariants hold
    by construction:

    * Every channel flagged as bad (BC) has a proportion of bad BCT samples
      — **among non-BT samples only** — that is strictly greater than
      ``thresh_bad_channels``.
    * Every sample flagged as bad (BT) has a proportion of bad BCT channels
      — **among non-BC (functional) channels only** — that is strictly
      greater than ``thresh_bad_times``.

    This guarantees that the bar-plot percentages in
    :func:`plot_artifact_structure` always reach the threshold for every
    channel marked as BC, and likewise for the line-plot percentages for
    every sample marked as BT.  The multi-cycle approach in
    :func:`define_bcbt` does not guarantee this because channels flagged in
    an early (lenient) cycle may fall below the final (strict) threshold
    once the full BT has been accumulated.

    The algorithm starts from the least-aggressive state — only forced bad
    channels in BC, no bad times — so it finds the **minimal** fixed point,
    i.e. the one that preserves the most data while satisfying the
    thresholds.

    Parameters
    ----------
    bct : numpy.ndarray
        Bad-channel-time mask with shape ``(n_channels, n_samples)`` for raw
        data or ``(n_epochs, n_channels, n_samples)`` for epochs.
    thresh_bad_times : float
        Proportion of functional (non-BC) channels that must be bad at a
        given sample for that sample to be marked as BT.
    thresh_bad_channels : float
        Proportion of functional (non-BT) samples that must be bad for a
        given channel for that channel to be marked as BC.
    bc_manual : numpy.ndarray | None, default=None
        Boolean array of shape ``(n_channels,)`` with manually forced bad
        channels.  These are always included in BC regardless of the
        threshold.
    max_iter : int, default=100
        Maximum number of alternating-update iterations.

    Returns
    -------
    bc : numpy.ndarray
        Bad-channel mask.
    bt : numpy.ndarray
        Bad-time mask.
    bcbt : numpy.ndarray
        Combined bad-data mask derived from ``bc`` and ``bt``.
    """

    # ---- normalise to 3-D (n_epochs, n_channels, n_samples) ---------------
    bct = np.asarray(bct, dtype=bool)
    if bct.ndim == 2:
        bct3 = bct[np.newaxis, :, :]
        dimension_added = True
    else:
        bct3 = bct
        dimension_added = False

    n_epochs, n_channels, n_samples = bct3.shape

    if bc_manual is None:
        bc_manual = np.zeros(n_channels, dtype=bool)
    else:
        bc_manual = np.asarray(bc_manual, dtype=bool)

    # ---- initialise: only forced bad channels, no bad times ---------------
    bc = np.zeros((n_epochs, n_channels, 1), dtype=bool)
    bt = np.zeros((n_epochs, 1, n_samples), dtype=bool)
    for ep in range(n_epochs):
        bc[ep, :, 0] = bc_manual

    # ---- alternating fixed-point iteration --------------------------------
    for iteration in range(max_iter):
        bc_old = bc.copy()
        bt_old = bt.copy()

        for ep in range(n_epochs):
            bct_ep = bct3[ep]           # (n_channels, n_samples)
            bc_ep  = bc[ep, :, 0]       # (n_channels,)

            # Update BT: among functional (non-BC) channels, what fraction
            # is bad at each sample?
            good_ch  = ~bc_ep
            n_good_ch = int(good_ch.sum())
            if n_good_ch > 0:
                p_bad_per_t = bct_ep[good_ch, :].sum(axis=0) / n_good_ch
            else:
                p_bad_per_t = np.zeros(n_samples)
            bt[ep, 0, :] = p_bad_per_t > thresh_bad_times

            # Update BC: among functional (non-BT) samples, what fraction
            # is bad for each channel?
            bt_ep_new = bt[ep, 0, :]    # use the BT just updated above
            good_t    = ~bt_ep_new
            n_good_t  = int(good_t.sum())
            if n_good_t > 0:
                p_bad_per_ch = bct_ep[:, good_t].sum(axis=1) / n_good_t
            else:
                p_bad_per_ch = np.zeros(n_channels)
            bc[ep, :, 0] = bc_manual | (p_bad_per_ch > thresh_bad_channels)

        # ---- convergence check -------------------------------------------
        bc_changed = int(np.sum(bc != bc_old))
        bt_changed = int(np.sum(bt != bt_old))
        print(f'Iteration {iteration + 1}: BC changed {bc_changed} channel(s), '
              f'BT changed {bt_changed} sample(s)')
        if bc_changed == 0 and bt_changed == 0:
            print(f'Converged after {iteration + 1} iteration(s).')
            break
    else:
        print(f'Warning: did not fully converge after {max_iter} iterations.')

    # ---- build combined mask ----------------------------------------------
    bcbt = np.zeros((n_epochs, n_channels, n_samples), dtype=bool)
    bcbt |= np.tile(bc, [1, 1, n_samples])
    bcbt |= np.tile(bt, [1, n_channels, 1])

    # ---- restore 2-D if input was 2-D -------------------------------------
    if dimension_added:
        bt   = bt[0]    # (1, n_samples)
        bc   = bc[0]    # (n_channels, 1)
        bcbt = bcbt[0]  # (n_channels, n_samples)

    return bc, bt, bcbt


def plot_artifact_structure(times, ch_names, bct, bc=None, bt=None, be=None, artifact='all', 
                            time_step=50, color_scheme='turbo', figsize=(12, 6), thresh_bad_channels=None, thresh_bad_times=None):
    """Plot artifact masks over channels and time/epochs.

    Parameters
    ----------
    times : numpy.ndarray
        Time vector in seconds.
    ch_names : list of str
        Channel names.
    bct : numpy.ndarray
        Bad-channel-time mask.
    bc : numpy.ndarray | None, default=None
        Bad-channel mask.
    bt : numpy.ndarray | None, default=None
        Bad-time mask.
    be : numpy.ndarray | None, default=None
        Bad-epoch mask.
    artifact : {'all', 'BCT', 'BT', 'BC', 'BE'}, default='all'
        Artifact layer to visualize.
    time_step : int, default=50
        Tick spacing for time axis in seconds.
    color_scheme : str, default='turbo'
        Matplotlib colormap name.
    figsize : tuple, default=(12, 6)
        Figure size in inches.
    thresh_bad_channels : float | None, default=None
        Threshold for bad channels.
    thresh_bad_times : float | None, default=None
        Threshold for bad times.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure containing the artifact heatmap.
    """

    # Import necessary modules
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    # Functions
    def prepare_cmap(ax, data, artifact, color_scheme='turbo', cax=None):
        if artifact == 'all':
            # Define tick labels and colormap for all artifact types
            # tick_labels = ['good', 'bad', 'BT', 'BC', 'BE']
            tick_labels = ['Good Data', 'Bad Data', 'Bad Time Point', 'Bad Channel', 'Bad Epoch']
            cmap = plt.get_cmap(color_scheme, len(tick_labels))
            mat = ax.imshow(data, cmap=cmap, vmin=-0.5, vmax=4.5, aspect='auto')
            cb = plt.colorbar(mat, cax=cax, ticks=np.arange(5))
            cb.set_ticklabels(tick_labels)
        else:
            # Define tick labels and colormap for all artifact types
            cmap = plt.get_cmap(color_scheme, len(np.unique(data)))
            mat = ax.imshow(data, cmap=cmap, vmin=np.min(data) - 0.5, vmax=np.max(data) + 0.5, aspect='auto')
            cb = plt.colorbar(mat, cax=cax, ticks=np.asarray(np.unique(data), dtype=int))
            colorbar_ticks = np.unique(data)
            # labels = ['good', 'bad', 'BT', 'BC', 'BE']
            labels = ['Good Data', 'Bad Data', 'Bad Time Point', 'Bad Channel', 'Bad Epoch']
            tick_labels = []
            for i in colorbar_ticks:
                tick_labels.append(labels[i])
            cb.set_ticklabels(tick_labels)

    def set_ticks(ax, data, t, time_step, sfreq, n_epochs, n_channels, n_samples, ch_names):        
        # Set x-axis ticks and labels
        ax.tick_params(axis="x", bottom=True, top=False, labeltop=False, labelbottom=True)
        if n_epochs > 1:
            ax.set_xticks(np.arange(0, n_epochs * n_samples, n_samples * 5))
            ax.set_xticklabels(np.arange(0, n_epochs, 5))
            ax.set_xlabel('Epoch #')
        else:
            ax.set_xticks(np.arange(0, np.shape(data)[1], time_step * sfreq))
            xticks = np.asarray(ax.get_xticks(), dtype=int)
            ax.set_xticklabels(t[xticks])   
            ax.set_xlabel('Time (s)')    
        
        yticks = np.arange(n_channels)
        ax.set_yticks(yticks)
        ax.set_yticklabels([ch_names[i] for i in yticks], fontsize=5)  # Use channel names for labels
        
        # Set subplot title, x-axis label, and y-axis label
        # ax.set_title(artifact)
        ax.set_ylabel('Channel #')

    # get some information about the data
    sfreq = 1/(times[1]-times[0])
    n_channels = len(ch_names)
    n_samples = len(times)
    if np.size(np.shape(bct)) == 2:
        n_epochs = 1
    if np.size(np.shape(bct)) == 3:
        n_epochs = np.shape(bct)[0]

    # Initialize a matrix to store artifact occurrence information
    M = np.zeros(np.shape(bct))

    # Populate the matrix 'M' based on the specified artifacts.
    # Accept masks that may be stored as 1D/2D/3D and normalize them.
    if artifact in ['BCT', 'all']:
        M[bct == 1] = 1

    if bt is not None and artifact in ['BT', 'all']:
        bt_ = np.asarray(bt)
        if bt_.ndim == 1:  # (n_samples,)
            bt_ = bt_[np.newaxis, np.newaxis, :]
        elif bt_.ndim == 2:  # (n_epochs, n_samples) or (1, n_samples)
            bt_ = bt_[:, np.newaxis, :]
        if bt_.shape[0] == 1 and n_epochs > 1:
            bt_ = np.repeat(bt_, n_epochs, axis=0)
        bt_mask = np.tile(bt_ == 1, [1, n_channels, 1])
        if bt_mask.shape == M.shape:
            M[bt_mask] = 2

    if bc is not None and artifact in ['BC', 'all']:
        bc_ = np.asarray(bc)
        if bc_.ndim == 1:  # (n_channels,)
            bc_ = bc_[np.newaxis, :, np.newaxis]
        elif bc_.ndim == 2:  # (n_epochs, n_channels) or (n_channels, 1)
            if bc_.shape[0] == n_channels and bc_.shape[1] == 1:
                bc_ = bc_[np.newaxis, :, :]
            else:
                bc_ = bc_[:, :, np.newaxis]
        if bc_.shape[0] == 1 and n_epochs > 1:
            bc_ = np.repeat(bc_, n_epochs, axis=0)
        bc_mask = np.tile(bc_ == 1, [1, 1, n_samples])
        if bc_mask.shape == M.shape:
            M[bc_mask] = 3

    if be is not None and artifact in ['BE', 'all']:
        be_ = np.asarray(be)
        if be_.ndim == 1:  # (n_epochs,)
            be_ = be_[:, np.newaxis, np.newaxis]
        elif be_.ndim == 2:  # (n_epochs, 1)
            be_ = be_[:, :, np.newaxis]
        if be_.shape[0] == 1 and n_epochs > 1:
            be_ = np.repeat(be_, n_epochs, axis=0)
        be_mask = np.tile(be_ == 1, [1, n_channels, n_samples])
        if be_mask.shape == M.shape:
            M[be_mask] = 4

    # Convert the artifact matrix to an integer data type for consistent plotting
    M = np.asarray(M, dtype=int)

    # --- Compute per-channel bad-data percentages (bar plot, left panel) ---
    # Normalise bct to 3D (n_epochs, n_channels, n_samples) for indexing
    bct_3d = np.asarray(bct)
    if bct_3d.ndim == 2:
        bct_3d = bct_3d[np.newaxis, :, :]

    if bt is not None:
        bt_p = np.asarray(bt)
        if bt_p.ndim == 1:
            bt_p = bt_p[np.newaxis, np.newaxis, :]
        elif bt_p.ndim == 2:
            bt_p = bt_p[:, np.newaxis, :]
        if bt_p.shape[0] == 1 and n_epochs > 1:
            bt_p = np.repeat(bt_p, n_epochs, axis=0)
        good_time_mask = ~bt_p[:, 0, :].astype(bool)  # (n_epochs, n_samples)
    else:
        good_time_mask = np.ones((n_epochs, n_samples), dtype=bool)

    if be is not None:
        be_p = np.asarray(be)
        if be_p.ndim == 1:  # (n_epochs,)
            be_p = be_p[:, np.newaxis]
        elif be_p.ndim == 3:  # (n_epochs, 1, 1)
            be_p = be_p[:, 0, :]
        bad_epoch_mask = be_p[:, 0].astype(bool)  # (n_epochs,)
        good_time_mask[bad_epoch_mask, :] = False

    n_good_times = int(good_time_mask.sum())
    pct_channels = np.array([
        float(bct_3d[:, i, :][good_time_mask].sum()) / n_good_times * 100
        if n_good_times > 0 else 0.0
        for i in range(n_channels)
    ])

    # --- Compute per-sample bad-channel percentages (line plot, bottom panel) ---
    # Normalise bc to (n_epochs, n_channels, 1) for indexing
    if bc is not None:
        bc_p = np.asarray(bc)
        if bc_p.ndim == 1:
            bc_p = bc_p[np.newaxis, :, np.newaxis]
        elif bc_p.ndim == 2:
            if bc_p.shape[0] == n_channels and bc_p.shape[1] == 1:
                bc_p = bc_p[np.newaxis, :, :]
            else:
                bc_p = bc_p[:, :, np.newaxis]
        if bc_p.shape[0] == 1 and n_epochs > 1:
            bc_p = np.repeat(bc_p, n_epochs, axis=0)
        good_ch_mask = ~bc_p[:, :, 0].astype(bool)  # (n_epochs, n_channels)
    else:
        good_ch_mask = np.ones((n_epochs, n_channels), dtype=bool)

    pct_times_list = []
    for ep in range(n_epochs):
        good_ch = good_ch_mask[ep, :]
        n_good_ch = int(good_ch.sum())
        pct_ep = (
            bct_3d[ep, good_ch, :].sum(axis=0).astype(float) / n_good_ch * 100
            if n_good_ch > 0 else np.zeros(n_samples)
        )
        pct_times_list.append(pct_ep)
    pct_times = np.concatenate(pct_times_list)  # (n_epochs * n_samples,)

    # --- Build figure with 3-panel layout ---
    # Columns: bar | heatmap | colorbar   Rows: main | line
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(2, 3,
                  figure=fig,
                  width_ratios=[1, 5, 0.15],
                  height_ratios=[5, 1],
                  hspace=0.04,
                  wspace=0.04)

    ax_heatmap = fig.add_subplot(gs[0, 1])
    ax_bar     = fig.add_subplot(gs[0, 0])
    ax_cbar    = fig.add_subplot(gs[0, 2])   # dedicated colorbar axis
    ax_line    = fig.add_subplot(gs[1, 1])
    ax_corner  = fig.add_subplot(gs[1, 0])
    ax_corner.axis('off')
    fig.add_subplot(gs[1, 2]).axis('off')    # empty corner next to colorbar

    # Build concatenated heatmap data
    if n_epochs == 1:
        data = M[0, :, :]
    else:
        data = M[0, :, :]
        for ep in np.arange(1, n_epochs):
            data = np.concatenate((data, M[ep, :, :]), axis=1)

    prepare_cmap(ax_heatmap, data, artifact, color_scheme=color_scheme, cax=ax_cbar)
    set_ticks(ax_heatmap, data, times, time_step, sfreq, n_epochs, n_channels, n_samples, ch_names)
    # Hide heatmap x-tick labels; they are reproduced on the line plot below
    ax_heatmap.tick_params(axis='x', labelbottom=False)
    ax_heatmap.set_xlabel('')

    # Derive bar/line color from the same 5-level colormap used by the heatmap.
    # index 1 → Bad Data (violet in turbo).
    _cmap5 = plt.get_cmap(color_scheme, 5)
    _norm5 = plt.Normalize(vmin=-0.5, vmax=4.5)
    color_bad = _cmap5(_norm5(1))   # Bad Data
    color_bt  = _cmap5(_norm5(2))   # Bad Time Point (threshold line, bottom panel)
    color_bc  = _cmap5(_norm5(3))   # Bad Channel (threshold line, left panel)

    # --- Bar plot (left panel) — channels on y, % bad data on x, inverted x ---
    ax_bar.barh(np.arange(n_channels), pct_channels, color=color_bad, height=0.8)
    if thresh_bad_channels is not None:
        t_pct = thresh_bad_channels * 100
        ax_bar.axvline(t_pct, color=color_bc, linestyle='--', linewidth=1.0,
                       label=f'{t_pct:.0f}%')
        ax_bar.legend(fontsize=6, loc='lower right')
    ax_bar.invert_xaxis()           # 0 % adjacent to heatmap
    ax_bar.set_xlabel('% bad data', fontsize=8)
    ax_bar.set_yticks([])
    ax_bar.set_ylim(ax_heatmap.get_ylim())  # align channel axis with heatmap

    # --- Line plot (bottom panel) — % bad channels over time / epochs ---
    x_line = np.arange(len(pct_times))
    ax_line.plot(x_line, pct_times, color=color_bad, linewidth=0.8)
    ax_line.fill_between(x_line, pct_times, alpha=0.3, color=color_bad)
    if thresh_bad_times is not None:
        t_pct = thresh_bad_times * 100
        ax_line.axhline(t_pct, color=color_bt, linestyle='--', linewidth=1.0,
                        label=f'{t_pct:.0f}%')
        ax_line.legend(fontsize=6, loc='upper right')
    if n_epochs > 1:
        for ep in range(1, n_epochs):
            ax_line.axvline(ep * n_samples - 0.5, color='gray', linestyle=':', linewidth=0.5)
    ax_line.set_ylabel('% bad ch', fontsize=8)
    ax_line.set_xlim(ax_heatmap.get_xlim())  # align time/epoch axis with heatmap
    # Reproduce x-axis ticks matching the heatmap
    if n_epochs > 1:
        ax_line.set_xticks(np.arange(0, n_epochs * n_samples, n_samples * 5))
        ax_line.set_xticklabels(np.arange(0, n_epochs, 5), fontsize=7)
        ax_line.set_xlabel('Epoch #', fontsize=8)
    else:
        xtick_pos = np.arange(0, n_samples, int(time_step * sfreq))
        xtick_pos = xtick_pos[xtick_pos < n_samples]
        ax_line.set_xticks(xtick_pos)
        ax_line.set_xticklabels(np.round(times[xtick_pos], 2), fontsize=7)
        ax_line.set_xlabel('Time (s)', fontsize=8)

    return fig
    


# %% CLASSE TO HOLD THE ARTIFACTS REJECTION MATRICES

class Artifacts:
    """Base container for artifact masks and related operations.

    Parameters
    ----------
    obj : mne.io.BaseRaw | mne.BaseEpochs
        Data object the masks are associated with.
    thresh_bad_channels : list of float, default=[0.7, 0.5, 0.3]
        Thresholds used to derive bad channels from bad-channel-time masks.
    thresh_bad_times : list of float, default=[0.7, 0.5, 0.3]
        Thresholds used to derive bad times from bad-channel-time masks.
    min_good_time : float, default=0
        Minimum good segment duration in seconds.
    min_bad_time : float, default=0
        Minimum bad segment duration in seconds.
    mask_time : float, default=0
        Buffer duration in seconds applied around bad segments.
    bcbt_method : {'functional', 'fix'}, default='functional'
        Algorithm used to derive BC and BT from BCT.
        ``'functional'`` uses :func:`define_bcbt_functional` (fixed-point
        iteration, single threshold, guaranteed consistency at convergence).
        ``'fix'`` uses :func:`define_bcbt_fix` (multi-cycle progressive
        thresholds).
    """

    def __init__(self, obj, 
                 thresh_bad_channels=0.30, thresh_bad_times=0.30, 
                 min_good_time=0, min_bad_time=0, mask_time=0, bcbt_method='functional'):

        # check the validity of the parameters
        data_time = obj.times[-1] - obj.times[0]
        if min_good_time < 0 or min_good_time >= data_time:
            raise ValueError(
                f"min_good_time must be between 0 and the total data duration ({data_time:.2f} s), got {min_good_time}."
            )
        if min_bad_time < 0 or min_bad_time > data_time:
            raise ValueError(
                f"min_bad_time must be between 0 and the total data duration ({data_time:.2f} s), got {min_bad_time}."
            )
        if bcbt_method not in ('functional', 'fix'):
            raise ValueError(
                f"bcbt_method must be 'functional' or 'fix', got {bcbt_method!r}."
            )

        if bcbt_method == 'functional':
            for name, val in (('thresh_bad_channels', thresh_bad_channels),
                              ('thresh_bad_times', thresh_bad_times)):
                if not np.isscalar(val):
                    raise ValueError(
                        f"When bcbt_method='functional', {name} must be a single float "
                        f"(e.g. 0.3), got {val!r}."
                    )
        else:  # 'fix'
            for name, val in (('thresh_bad_channels', thresh_bad_channels),
                              ('thresh_bad_times', thresh_bad_times)):
                if np.isscalar(val) or len(val) < 1:
                    raise ValueError(
                        f"When bcbt_method='fix', {name} must be a non-empty list of "
                        f"thresholds (e.g. [0.7, 0.5, 0.3]), got {val!r}."
                    )
                if any(val[i] <= val[i + 1] for i in range(len(val) - 1)):
                    raise ValueError(
                        f"When bcbt_method='fix', {name} must be strictly decreasing "
                        f"(e.g. [0.7, 0.5, 0.3]), got {list(val)!r}."
                    )

        base_epochs_type = getattr(mne, "BaseEpochs", mne.epochs.BaseEpochs)
        if not isinstance(obj, (mne.io.BaseRaw, base_epochs_type)):
            raise ValueError("The object must be an instance of mne.io.Raw or mne.Epochs.")
        
        # Get data dimensions
        n_channels, n_samples, n_epochs = get_data_size(obj)

        # Initialize artifact matrices based on the type of the input object.
        if isinstance(obj, mne.io.BaseRaw):
            artifacts_types = {
                'BCT': np.full((n_channels, n_samples), False),  # Bad Channel Time
                'BC': np.full((n_channels, 1), False),  # Bad Channel
                'BCmanual': np.full((n_channels), False),  # Bad Channel (manual input)
                'BT': np.full((1, n_samples), False),  # Bad Time
                'CCT': np.full((n_channels, n_samples), False),  # Corrected Channel Time
            }
        elif isinstance(obj, base_epochs_type):
            artifacts_types = {
                'BCT': np.full((n_epochs, n_channels, n_samples), False),  # Bad Channel Time
                'BC': np.full((n_epochs, n_channels, 1), False),  # Bad Channel
                'BCmanual': np.full((n_channels), False),  # Bad Channel (manual input)
                'BT': np.full((n_epochs, 1, n_samples), False),  # Bad Time
                'CCT': np.full((n_epochs, n_channels, n_samples), False),  # Corrected Channel Time
                'BE': np.full(n_epochs, False),  # Bad Epoch, shape (n_epochs,)
            }

        if not hasattr(obj, 'artifacts'):
            # If the EEG object does not contain an artifacts attribute, set it up.
            print("Initializing artifacts structure")
            if isinstance(obj, mne.io.BaseRaw):
                self.object_type = 'raw'
            elif isinstance(obj, base_epochs_type):
                self.object_type = 'epochs'
            self.params = dict(thresh_bad_channels=thresh_bad_channels, thresh_bad_times=thresh_bad_times,
                               min_good_time=min_good_time, min_bad_time=min_bad_time, mask_time=mask_time,
                               bcbt_method=bcbt_method)
            self.n_epochs = n_epochs
            self.n_channels = n_channels
            self.n_samples = n_samples
            self.artifacts_types_names = list(artifacts_types.keys())
            self.ch_names = obj.ch_names
            self.sfreq = obj.info['sfreq']
            self.times = obj.times
            # recorded reference channels (apice.reference); set with from_raw / from_epochs
            self.reference_channels = []
            self.ref_mask = np.zeros(n_channels, bool)
            # Assign the initialized matrices to the attributes.
            for artifact_type in artifacts_types.keys():
                setattr(self, artifact_type, artifacts_types[artifact_type])
                
        else:
            print("Artifacts structure already exists. Nothing is initialized.")

    def print_summary(self):
        """Summarize mask occupancy percentages in a table.

        Returns
        -------
        summary : prettytable.PrettyTable
            Table with one column per artifact mask and percentage of True
            values.
        """
        
        # Initialize table
        summary = PrettyTable()
        
        # Calculate and add data to the summary table.
        for artifact_key in self.artifacts_types_names:
            if hasattr(self, artifact_key):
                total_elements = np.size(getattr(self, artifact_key))
                total_true_elements = np.sum(getattr(self, artifact_key))
                percentage = np.round(total_true_elements / total_elements * 100, 2)
                summary.add_column(artifact_key, [f"{percentage}%"])

        return summary
    
    def set_bcmanual(self, bc_manual):
        """Set manual bad-channel flags from channel names.

        Parameters
        ----------
        bc_manual : list of str
            Channel names to mark as manually bad.

        Returns
        -------
        None
        """
        self.BCmanual = np.asarray([ch in bc_manual for ch in self.ch_names])
    
    def update_params(self, **kwargs):
        """Update artifact-derivation parameters.

        Parameters
        ----------
        **kwargs
            Parameter names and new values.

        Returns
        -------
        None

        Raises
        ------
        KeyError
            If a parameter name is not recognized.
        """
        for key, value in kwargs.items():
            if key in self.params:
                self.params[key] = value
            else:
                raise KeyError(f"Parameter '{key}' is not a valid parameter. Valid parameters are: {list(self.params.keys())}")

    def copy(self):
        """Return a deep copy of the artifacts object and all rejection matrices."""
        return copy.deepcopy(self)

    def _thresh(self, key):
        """Return the scalar threshold for *key*, whether stored as float or list."""
        val = self.params[key]
        return val if np.isscalar(val) else val[-1]

    
class ArtifactsRaw(Artifacts):
    """
    Class representing the artifacts in raw EEG data.
    
    This class holds and manages an artifact rejection matrix for an EEG dataset,
    providing facilities to access and update information about various types of artifacts.
       
    The artifact rejection matrix contains several fields that denote different aspects of data quality:
    - BCT: Bad Channel Time - samples that are bad for specific channels over time.
    - BC: Bad Channel - channels that are bad throughout the recording.
    - BCmanual: Bad Channel (manual) - manually specified bad channels.
    - BT: Bad Time - time segments that are bad across all channels.
    - CCT: Corrected Channel Time - samples that have been corrected over time.
    """

    def __init__(self, raw, **kwargs):
        """Create artifact masks for a raw recording.

        Parameters
        ----------
        raw : mne.io.BaseRaw
            Raw EEG object.
        **kwargs
            Additional parameters forwarded to :class:`Artifacts`.

        Returns
        -------
        None
        """

        # Check if the raw object is an mne.io.BaseRaw object
        if not isinstance(raw,  mne.io.BaseRaw):
            raise ValueError("The raw object must be an instance of mne.io.BaseRaw.")

        super().__init__(raw, **kwargs)
        if hasattr(self, 'n_channels'):
            # what the masks are tied to (own copies: raw.ch_names is the
            # info's list and would change with the data)
            self.ch_names = list(raw.ch_names)
            self.first_samp = int(raw.first_samp)
            self.times = np.asarray(raw.times).copy()
            # recording boundaries (apice.boundaries): sample indices where a new
            # segment starts; derived from the annotations, refreshed at every
            # step (apice.steps.prepare), not saved in the sidecar
            from apice.boundaries import get_boundaries
            self.breaks = get_boundaries(raw)
            # provenance layers (docs/pipeline.md, section 3)
            from apice.artifacts_sync import init_layers
            init_layers(self)

    # ---- plain MNE objects (architecture step 1, see apice.artifacts_sync)
    @classmethod
    def from_raw(cls, raw, reference_channels=None, verbose=True, **params):
        """Artifacts for a plain MNE Raw: ``info['bads']`` -> manual bad
        channels, ``BAD_apice`` annotations read (other annotations: see
        ``incorporate_annotations``). ``reference_channels``: the recorded
        reference channel(s), flat in the original reference, which APICE then
        never marks bad nor interpolates (see ``apice.reference``)."""
        from apice.artifacts_sync import from_mne
        return from_mne(raw, verbose=verbose, reference_channels=reference_channels, **params)

    def detect_bad_channels(self, raw, cfg=None, l_freq=None, h_freq=None, incorporate=None, verbose=True,
                            thresholds='record'):
        """Detect bad channels (see ``apice.steps.detect_bad_channels``)."""
        from apice import steps
        steps.detect_bad_channels(raw, self, cfg=cfg, l_freq=l_freq, h_freq=h_freq, thresholds=thresholds,
                                  incorporate=incorporate, verbose=verbose)
        return self

    def detect_glitches(self, raw, cfg=None, l_freq=None, h_freq=None, incorporate=None, verbose=True,
                        thresholds='record'):
        """Detect glitches (see ``apice.steps.detect_glitches``)."""
        from apice import steps
        steps.detect_glitches(raw, self, cfg=cfg, l_freq=l_freq, h_freq=h_freq, thresholds=thresholds,
                              incorporate=incorporate, verbose=verbose)
        return self

    def detect_artifacts(self, raw, cfg=None, l_freq=None, h_freq=None, incorporate=None, verbose=True,
                         thresholds='record'):
        """Detect artifacts (see ``apice.steps.detect_artifacts``)."""
        from apice import steps
        steps.detect_artifacts(raw, self, cfg=cfg, l_freq=l_freq, h_freq=h_freq, thresholds=thresholds,
                               incorporate=incorporate, verbose=verbose)
        return self

    def correct_target_pca(self, raw, cfg=None, incorporate=None, verbose=True):
        """Target PCA correction (see ``apice.steps.correct_target_pca``)."""
        from apice import steps
        steps.correct_target_pca(raw, self, cfg=cfg, incorporate=incorporate, verbose=verbose)
        return self

    def correct_spline_segments(self, raw, cfg=None, incorporate=None, verbose=True):
        """Segment-wise spline correction (see ``apice.steps.correct_spline_segments``)."""
        from apice import steps
        steps.correct_spline_segments(raw, self, cfg=cfg, incorporate=incorporate, verbose=verbose)
        return self

    def correct_spline_channels(self, raw, cfg=None, incorporate=None, verbose=True):
        """Channel-wise spline correction (see ``apice.steps.correct_spline_channels``)."""
        from apice import steps
        steps.correct_spline_channels(raw, self, cfg=cfg, incorporate=incorporate, verbose=verbose)
        return self

    def segment(self, raw, events, event_id, reject_by_annotation=False, verbose=True, **epoching_kwargs):
        """Epoch ``raw``; returns ``(epochs, artifacts_epochs)`` (see ``apice.steps.segment``)."""
        from apice import steps
        return steps.segment(raw, self, events, event_id, reject_by_annotation=reject_by_annotation,
                             verbose=verbose, **epoching_kwargs)

    def plot_percentage_of_bad_data_across_sensors(self, raw):
        """Topographic percentage of bad data per channel (bad times excluded)."""
        from apice import epochs_rejection as er
        return er.plot_percentage_of_bad_data_across_sensors(raw, self)

    def align_to(self, raw, verbose=True):
        """Realign the masks to ``raw`` after MNE operations (channels by name,
        time by absolute sample). Raises ``AlignmentError`` when impossible."""
        from apice.artifacts_sync import align
        return align(self, raw, verbose=verbose)

    def segments(self, raw):
        """Continuous segments of ``raw`` between boundaries, ``(n_seg, 2)``
        ``[start, stop)`` sample indices of the masks' time axis. Derived from
        the annotations each time (see ``apice.boundaries.get_segments``)."""
        from apice.boundaries import get_segments
        if raw.n_times != self.n_samples or int(raw.first_samp) != self.first_samp:
            from apice.artifacts_sync import AlignmentError
            raise AlignmentError("raw and the artifact masks cover different samples; "
                                 "call align_to(raw) first")
        return get_segments(raw)

    def export_to(self, raw):
        """Write BC to ``raw.info['bads']`` and BT to ``BAD_apice`` annotations."""
        from apice.artifacts_sync import export
        export(self, raw)

    def sync_from(self, raw, verbose=True):
        """Check what the user changed among APICE's marks in ``raw`` since the last export."""
        from apice.artifacts_sync import sync
        return sync(self, raw, verbose=verbose)

    def save(self, fname, overwrite=False):
        """Save the masks, layers and parameters to a sidecar file (.npz)."""
        from apice.artifacts_sync import save
        save(self, fname, overwrite=overwrite)

    def incorporate_annotations(self, raw, pattern, source='manual', remove=False, verbose=True):
        """Add annotations of ``raw`` matching ``pattern`` (fnmatch, case
        insensitive) to BCT, recorded as ``source``; optionally remove them
        from ``raw``. See ``apice.artifacts_sync.incorporate``."""
        from apice.artifacts_sync import incorporate
        return incorporate(self, raw, pattern, source=source, remove=remove, verbose=verbose)

    def _apply_layers(self, bc, bt):
        """BC = (derived & ~BCgood) | BCmanual; BT = derived & ~BTgood."""
        bc = np.asarray(bc, bool).reshape(-1)
        bt = np.asarray(bt, bool).reshape(-1)
        if hasattr(self, 'BCgood'):
            bc = (bc & ~self.BCgood) | np.asarray(self.BCmanual, bool).reshape(-1)
        if hasattr(self, 'BTgood'):
            bt = bt & ~self.BTgood
        bc = _ref.without_reference(self, bc)
        return bc, bt

    def update_bc(self, bc):
        """Merge a new bad-channel mask into ``BC``.

        Parameters
        ----------
        bc : array-like
            Channel-wise bad flags.

        Returns
        -------
        None
        """
        bc = np.reshape(bc,(self.n_channels, 1))
        self.BC = np.logical_or(bc, self.BC)

    def update_bt(self, bt):
        """Merge a new bad-time mask into ``BT``.

        Parameters
        ----------
        bt : array-like
            Time-wise bad flags.

        Returns
        -------
        None
        """
        bt = np.reshape(bt,(1, self.n_samples))
        self.BT = np.logical_or(bt, self.BT)
 
    def set_bc(self, bc):
        """Set the bad-channel mask.

        Parameters
        ----------
        bc : array-like
            Channel-wise bad flags.

        Returns
        -------
        None
        """
        self.BC = np.reshape(bc,(self.n_channels, 1))

    def set_bt(self, bt):
        """Set the bad-time mask.

        Parameters
        ----------
        bt : array-like
            Time-wise bad flags.

        Returns
        -------
        None
        """
        self.BT = np.reshape(bt,(1, self.n_samples))
        
    def reset_bc(self):
        """Reset ``BC`` to all-good values.

        Returns
        -------
        None
        """
        self.BC = np.full((self.n_channels, 1), False)

    def reset_bt(self):
        """Reset ``BT`` to all-good values.

        Returns
        -------
        None
        """
        self.BT = np.full((1, self.n_samples), False)

    def include_short_bad_segments(self, time_limit):
        """Restore very short bad segments as good.

        Parameters
        ----------
        time_limit : float
            Maximum bad-segment duration in seconds to restore.

        Returns
        -------
        None
        """
        samples_limit = int(np.round(time_limit*self.sfreq))
        bt, _ = include_short_bad_segments(self.BT.flatten(), samples_limit, breaks=getattr(self, 'breaks', None))
        self.set_bt(bt)
              
    def reject_short_good_segments(self, time_limit):
        """Reject very short good intervals.

        Parameters
        ----------
        time_limit : float
            Maximum good-segment duration in seconds to reject.

        Returns
        -------
        None
        """
        samples_limit = int(np.round(time_limit*self.sfreq))
        bt, _ = reject_short_good_segments(self.BT.flatten(), samples_limit, breaks=getattr(self, 'breaks', None))
        self.set_bt(bt)
    
    def mask_bad_segments(self, time_mask):
        """Expand bad segments with a temporal buffer.

        Parameters
        ----------
        time_mask : float
            Buffer duration in seconds added around bad segments.

        Returns
        -------
        None
        """
        mask_samples = int(np.round(time_mask*self.sfreq))
        bt, _ = mask_bad_segments(self.BT.flatten(), mask_samples, breaks=getattr(self, 'breaks', None))
        self.set_bt(bt)
        
    def define_bcbt(self, keep_rejected_previous=None, plot_rejection_matrix=False):
        """Recompute bad-channel and bad-time masks from ``BCT``.

        Parameters
        ----------
        keep_rejected_previous : {'bt', 'bc'} | None, default=None
            Preserve previously rejected times or channels before recomputing
            (``bcbt_method='fix'`` only; ignored with a warning otherwise).
        plot_rejection_matrix : bool, default=False
            If True, display the resulting artifact structure figure.

        Returns
        -------
        None
        """
        
        print('Identifying bad samples and channels...')

        # Select algorithm and compute BC/BT
        method = self.params.get('bcbt_method', 'functional')
        if method == 'functional':
            if keep_rejected_previous is not None:
                # not supported by the fixed-point method (forced bad times /
                # channels are handled by the provenance layers, see
                # docs/pipeline.md, section 3); it used to be ignored silently
                warnings.warn("keep_rejected_previous is ignored with bcbt_method='functional' "
                              "(only manual bad channels, BCmanual, are kept)", stacklevel=2)
            # without the active (flat) reference channels (apice.reference)
            bc, bt, _ = _ref.derive(
                define_bcbt_functional, self, self.BCT, self.BCmanual,
                self.params['thresh_bad_times'],
                self.params['thresh_bad_channels'],
            )
        else:
            if keep_rejected_previous == 'bt':
                bt_pre = self.BT == 1
            else:
                bt_pre = None
            if keep_rejected_previous == 'bc':
                bc_pre = self.BC == 1
            else:
                bc_pre = None
            bc, bt, _ = _ref.derive(
                define_bcbt_fix, self, self.BCT, self.BCmanual,
                self.params['thresh_bad_times'],
                self.params['thresh_bad_channels'],
                bt=bt_pre, bc=bc_pre,
            )

        # Remove too short artifacts
        samples_limit = int(np.round(self.params['min_bad_time']*self.sfreq))
        breaks = getattr(self, 'breaks', None)   # recording boundaries (apice.boundaries)
        bt, _ = include_short_bad_segments(bt, samples_limit, axis=1, breaks=breaks)
        
        # Mask around short artifacts
        mask_samples = int(np.round(self.params['mask_time']*self.sfreq))
        bt, _ = mask_bad_segments(bt, mask_samples, axis=1, breaks=breaks)
        
        # Remove too short periods with non artifacts
        samples_limit = int(np.round(self.params['min_good_time']*self.sfreq))
        bt, _ = reject_short_good_segments(bt, samples_limit, axis=1, breaks=breaks)

        # manual bad channels and "good" overrides (provenance layers)
        bc, bt = self._apply_layers(bc, bt)

        # Update rejected data (active reference channels: never bad, BCT = bad times)
        self.set_bc(bc)
        self.set_bt(bt)
        _ref.enforce(self)

        # Display rejected data
        self.display_rejected_data()
        print('\n\nSUMMARY: Artifacts')
        print(self.print_summary())
        print('\n')

        # Plot rejection matrix
        if plot_rejection_matrix:
            self.plot_artifact_structure(artifact='all')
                   
    def display_rejected_data(self):
        """Print summary percentages of rejected time and channels.

        Returns
        -------
        None
        """
        print(f"Total BAD TIMES __________________________________ {np.sum(self.BT) / self.n_samples * 100:.2f}%")
        print(f"Total BAD CHANNELS _______________________________ {np.sum(self.BC) / self.n_channels * 100:.2f}%")
                  
    def plot_artifact_structure(self, artifact='all',time_step=50, color_scheme='turbo'):
        """Plot current raw artifact masks.

        Parameters
        ----------
        artifact : {'all', 'BCT', 'BT', 'BC', 'BE'}, default='all'
            Artifact layer to display.
        time_step : int, default=50
            Tick spacing for the time axis.
        color_scheme : str, default='turbo'
            Matplotlib colormap name.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Artifact structure figure.
        """
        bct = self.BCT.copy()
        bc = self.BC.copy()
        bt = self.BT.copy()
        bct = bct[np.newaxis, :, :]  # Add an epoch dimension for compatibility with the plotting function
        bc = bc[np.newaxis, :, :]  # Add an epoch dimension for compatibility with the plotting function
        bt = bt[np.newaxis, :, :]  # Add an epoch dimension for compatibility with the plotting function

        return plot_artifact_structure(self.times, self.ch_names, bct, bc=bc, bt=bt, be=None,
                       artifact=artifact, time_step=time_step, color_scheme=color_scheme,
                       thresh_bad_channels=self._thresh('thresh_bad_channels'),
                       thresh_bad_times=self._thresh('thresh_bad_times'))

    def plot_bad_channels_bar(self):
        """Bar plot of bad-data percentage per channel, excluding bad-time samples.

        For each channel the percentage is computed as the fraction of samples
        in ``BCT`` that are True, counted only over samples where ``BT`` is
        False (i.e. samples not already flagged as bad times).  A horizontal
        line marks the final ``thresh_bad_channels`` threshold.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Bar chart figure.
        """
        import matplotlib.pyplot as plt

        # Good-time mask: BT shape is (1, n_samples)
        idx_good = self.BT[0, :] == False  # noqa: E712
        n_good = idx_good.sum()

        pct = np.array([
            self.BCT[i, idx_good].sum() / n_good * 100 if n_good > 0 else 0.0
            for i in range(self.n_channels)
        ])

        fig, ax = plt.subplots(figsize=(max(8, self.n_channels * 0.15), 4))
        ax.bar(np.arange(self.n_channels), pct, color='steelblue', width=0.8)
        thresh = self._thresh('thresh_bad_channels') * 100
        ax.axhline(thresh, color='red', linestyle='--', linewidth=1.2,
                   label=f'Threshold ({thresh:.0f}%)')
        ax.set_xticks(np.arange(self.n_channels))
        ax.set_xticklabels(self.ch_names, rotation=90, fontsize=5)
        ax.set_xlabel('Channel')
        ax.set_ylabel('Bad data (%)')
        ax.set_title('Percentage of bad data per channel (excluding bad times)')
        ax.legend()
        fig.tight_layout()
        return fig

    def plot_bad_times_line(self):
        """Line plot of bad-channel percentage at each time sample, excluding bad channels.

        For each sample the percentage is computed as the fraction of channels
        in ``BCT`` that are True, counted only over channels where ``BC`` is
        False (i.e. channels not already flagged as bad channels).  A
        horizontal line marks the final ``thresh_bad_times`` threshold.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Line plot figure.
        """
        import matplotlib.pyplot as plt

        # Good-channel mask: BC shape is (n_channels, 1)
        good_ch = self.BC[:, 0] == False  # noqa: E712
        n_good_ch = good_ch.sum()

        if n_good_ch > 0:
            pct = self.BCT[good_ch, :].sum(axis=0) / n_good_ch * 100
        else:
            pct = np.zeros(self.n_samples)

        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(self.times, pct, color='steelblue', linewidth=0.8)
        ax.fill_between(self.times, pct, alpha=0.3, color='steelblue')
        thresh = self._thresh('thresh_bad_times') * 100
        ax.axhline(thresh, color='red', linestyle='--', linewidth=1.2,
                   label=f'Threshold ({thresh:.0f}%)')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Bad channels (%)')
        ax.set_title('Percentage of bad channels over time (excluding bad channels)')
        ax.legend()
        fig.tight_layout()
        return fig


class ArtifactsEpochs(Artifacts):
    """
    Class representing the artifacts in Epochs EEG data.
    
    This class holds and manages an artifact rejection matrix for an EEG dataset,
    providing facilities to access and update information about various types of artifacts.
       
    The artifact rejection matrix contains several fields that denote different aspects of data quality:
    - BCT: Bad Channel Time - samples that are bad for specific channels over time.
    - BC: Bad Channel - channels that are bad throughout the recording.
    - BCmanual: Bad Channel (manual) - manually specified bad channels.
    - BT: Bad Time - time segments that are bad across all channels.
    - BE: Bad Epochs - epochs that are bad across all channels and times.
    - CCT: Corrected Channel Time - samples that have been corrected over time.
    """



    def __init__(self, epochs, **kwargs):
        """Create artifact masks for an epoched dataset.

        Parameters
        ----------
        epochs : mne.BaseEpochs
            Epoched EEG object.
        **kwargs
            Additional parameters forwarded to :class:`Artifacts`.

        Returns
        -------
        None
        """

        # Accept all MNE epochs containers (Epochs, EpochsArray, and subclasses).
        base_epochs_type = getattr(mne, "BaseEpochs", mne.epochs.BaseEpochs)
        if not isinstance(epochs, base_epochs_type):
            raise ValueError(
                f"The epochs object must be an instance of mne.BaseEpochs, got {type(epochs)}."
            )
        
        # if kwargs is empty load default parameters
        if not kwargs:
            kwargs = get_cfg(None, 'define_bcbt_epochs_config.json')
        super().__init__(epochs, **kwargs)
        self.rejection_reasons = [set() for _ in range(self.n_epochs)]
        if hasattr(self, 'n_channels'):
            # identity of the epochs and provenance layers (architecture step 3)
            from apice.artifacts_sync_epochs import init_layers
            init_layers(self, epochs)

    # ---- plain MNE epochs (architecture step 3, see apice.artifacts_sync_epochs)
    @classmethod
    def from_epochs(cls, epochs, reference_channels=None, verbose=True, **params):
        """Artifacts for plain MNE epochs (``info['bads']`` -> manual bad channels;
        an ``apice_bad`` metadata column -> bad epochs). ``reference_channels``:
        see ``ArtifactsRaw.from_raw``."""
        from apice.artifacts_sync_epochs import from_mne
        return from_mne(epochs, verbose=verbose, reference_channels=reference_channels, **params)

    def align_to(self, epochs, verbose=True):
        """Realign the masks to ``epochs`` after MNE operations (epochs by
        ``selection``, channels by name, samples by time)."""
        from apice.artifacts_sync_epochs import align
        return align(self, epochs, verbose=verbose)

    def export_to(self, epochs):
        """Bad channels to ``info['bads']``, bad epochs and reasons to ``epochs.metadata``."""
        from apice.artifacts_sync_epochs import export
        export(self, epochs)

    def sync_from(self, epochs, verbose=True):
        """Read back changes to APICE's marks (``info['bads']``, ``metadata['apice_bad']``)."""
        from apice.artifacts_sync_epochs import sync
        return sync(self, epochs, verbose=verbose)

    def save(self, fname, overwrite=False):
        """Save to a sidecar file (.npz)."""
        from apice.artifacts_sync_epochs import save
        save(self, fname, overwrite=overwrite)

    def bad_epochs(self):
        """Bad epochs including the user's decisions: (BE & ~BEgood) | BEmanual."""
        from apice.artifacts_sync_epochs import be_view
        return be_view(self)

    def _step(self, epochs, func, step=None, cfg=None):
        from apice import steps
        return steps.run_on_artifacts(epochs, self, func, step=step, cfg=cfg)

    def detect_bad_channels(self, epochs, cfg=None, verbose=True, thresholds='record'):
        """Detect bad channels (see ``apice.steps.detect_bad_channels``)."""
        from apice import steps
        steps.detect_bad_channels(epochs, self, cfg=cfg, verbose=verbose, thresholds=thresholds)
        return self

    def detect_glitches(self, epochs, cfg=None, verbose=True, thresholds='record'):
        """Detect glitches (see ``apice.steps.detect_glitches``)."""
        from apice import steps
        steps.detect_glitches(epochs, self, cfg=cfg, verbose=verbose, thresholds=thresholds)
        return self

    def detect_artifacts(self, epochs, cfg=None, verbose=True, thresholds='record'):
        """Detect artifacts (see ``apice.steps.detect_artifacts``)."""
        from apice import steps
        steps.detect_artifacts(epochs, self, cfg=cfg, verbose=verbose, thresholds=thresholds)
        return self

    def correct_target_pca(self, epochs, cfg=None, verbose=True):
        """Target PCA correction (see ``apice.steps.correct_target_pca``)."""
        from apice import steps
        steps.correct_target_pca(epochs, self, cfg=cfg, verbose=verbose)
        return self

    def correct_spline_segments(self, epochs, cfg=None, verbose=True):
        """Segment-wise spline correction (see ``apice.steps.correct_spline_segments``)."""
        from apice import steps
        steps.correct_spline_segments(epochs, self, cfg=cfg, verbose=verbose)
        return self

    def correct_spline_channels(self, epochs, cfg=None, verbose=True):
        """Channel-wise spline correction (see ``apice.steps.correct_spline_channels``)."""
        from apice import steps
        steps.correct_spline_channels(epochs, self, cfg=cfg, verbose=verbose)
        return self

    def normalize(self, epochs, **kwargs):
        """Normalize the epoch data in place (see ``epochs_rejection.normalize_epochs``)."""
        from apice.epochs_rejection import normalize_epochs
        self._step(epochs, lambda e: normalize_epochs(e, **kwargs), step="normalize", cfg=kwargs)
        return self

    def define_bad_epochs(self, epochs, **kwargs):
        """All bad-epoch criteria (see ``epochs_rejection.define_bad_epochs``)."""
        from apice import epochs_rejection as er
        self._step(epochs, lambda e: er.define_bad_epochs(e, self, **kwargs),
                   step="define_bad_epochs", cfg=kwargs)
        return self

    def _criterion(self, epochs, name, func, kwargs):
        out = {}
        self._step(epochs, lambda e: out.setdefault("r", func(e)), step=name, cfg=kwargs)
        return out["r"]

    def define_bad_epochs_artifacts(self, epochs, **kwargs):
        """Bad epochs by amount of bad data (see ``epochs_rejection.define_bad_epochs_artifacts``)."""
        from apice import epochs_rejection as er
        return self._criterion(epochs, "define_bad_epochs_artifacts",
                               lambda e: er.define_bad_epochs_artifacts(e, self, **kwargs), kwargs)

    def define_bad_epochs_dist(self, epochs, **kwargs):
        """Bad epochs by distance to the average (see ``epochs_rejection.define_bad_epochs_dist``)."""
        from apice import epochs_rejection as er
        return self._criterion(epochs, "define_bad_epochs_dist",
                               lambda e: er.define_bad_epochs_dist(e, self, **kwargs), kwargs)

    def define_bad_epochs_gfp(self, epochs, **kwargs):
        """Bad epochs by GFP (see ``epochs_rejection.define_bad_epochs_gfp``)."""
        from apice import epochs_rejection as er
        return self._criterion(epochs, "define_bad_epochs_gfp",
                               lambda e: er.define_bad_epochs_gfp(e, self, **kwargs), kwargs)

    def define_bad_epochs_manual(self, epochs, bad_epochs, rejection_reason='manual', keeppre=True):
        """Bad epochs from a boolean vector (see ``epochs_rejection.define_bad_epochs_manual``)."""
        from apice import epochs_rejection as er
        kw = dict(rejection_reason=rejection_reason, keeppre=keeppre)
        return self._criterion(epochs, "define_bad_epochs_manual",
                               lambda e: er.define_bad_epochs_manual(self, bad_epochs, **kw), kw)

    def remove_bad_epochs(self, epochs, reasons=None):
        """Drop the bad epochs from ``epochs`` (all, or those with one of
        ``reasons``), applying the user's decisions (``BEgood`` / ``BEmanual``)."""
        from apice import epochs_rejection as er

        def drop(e):
            if reasons is None:
                to_drop = self.bad_epochs()
            else:
                to_drop = er.epochs_to_remove(self, reasons) & ~self.BEgood
            e.drop(np.asarray(to_drop, bool), reason='bad epoch')
            self.align_to(e, verbose=False)
        self._step(epochs, drop, step="remove_bad_epochs", cfg=dict(reasons=reasons))
        return self

    def plot_percentage_of_bad_data_across_sensors(self, epochs):
        """Topographic percentage of bad data per channel across epochs."""
        from apice import epochs_rejection as er
        return er.plot_percentage_of_bad_data_across_sensors(epochs, self)

    def plot_rejection_summary(self):
        """Epoch rejection with per-epoch rejection reasons."""
        from apice import epochs_rejection as er
        return er.plot_rejection_summary(self)

    def plot(self, epochs, block=True, bad_channel_color='darkorange', verbose=True, **plot_kwargs):
        """Browse ``epochs`` with APICE's bad epochs marked; clicks are read back on close.

        Marked epochs become bad (reason 'manual'), unmarked APICE bad epochs
        good, and channels marked in the browser manual bad channels. The
        epochs keep all their epochs. See :func:`apice.plot_epochs.plot`."""
        from apice.plot_epochs import plot
        return plot(self, epochs, block=block, bad_channel_color=bad_channel_color,
                    verbose=verbose, **plot_kwargs)

    def update_bc(self, bc):
        """Merge a new epoch-wise bad-channel mask into ``BC``."""
        bc = np.reshape(bc,(self.n_epochs, self.n_channels, 1))
        self.BC = np.logical_or(bc, self.BC)

    def update_bt(self, bt):
        """Merge a new epoch-wise bad-time mask into ``BT``."""
        bt = np.reshape(bt,(self.n_epochs, 1, self.n_samples))
        self.BT = np.logical_or(bt, self.BT)
 
    def update_be(self, be):
        """Merge a new bad-epoch mask into ``BE``."""
        be = np.reshape(be, self.n_epochs)
        # reshape the stored mask too, in case it comes from an older object
        # where BE was (n_epochs, 1, 1); otherwise OR-ing broadcasts to 3-D
        self.BE = np.logical_or(be, np.reshape(self.BE, self.n_epochs))
 
    def set_bc(self, bc):
        """Set the epoch-wise bad-channel mask."""
        self.BC = np.reshape(bc,(self.n_epochs, self.n_channels, 1))

    def set_bt(self, bt):
        """Set the epoch-wise bad-time mask."""
        self.BT = np.reshape(bt,(self.n_epochs, 1, self.n_samples))
 
    def set_be(self, be):
        """Set the bad-epoch mask."""
        self.BE = np.reshape(be, self.n_epochs)

    def reset_bc(self):
        """Reset ``BC`` to all-good values."""
        self.BC = np.full((self.n_epochs, self.n_channels, 1), False)

    def reset_bt(self):
        """Reset ``BT`` to all-good values."""
        self.BT = np.full((self.n_epochs, 1, self.n_samples), False)

    def reset_be(self):
        """Reset ``BE`` to all-good values."""
        self.BE = np.full(self.n_epochs, False)
        self.rejection_reasons = [set() for _ in range(self.n_epochs)]

    # -------------------------------------------------- keep masks in sync
    # Used by align_to (apice.artifacts_sync_epochs) after MNE operations that
    # select epochs, channels or samples, so the masks always match the data.

    def _select_epochs(self, idx):
        """Keep the epochs ``idx`` (indices into the current epochs)."""
        idx = np.asarray(idx, dtype=int)
        for key in ('BCT', 'BC', 'BT', 'CCT', 'BE'):
            setattr(self, key, np.asarray(getattr(self, key))[idx])
        self.rejection_reasons = [self.rejection_reasons[i] for i in idx]
        self.n_epochs = int(idx.size)

    def _select_channels(self, ch_names):
        """Match the channel axis to ``ch_names``: channels kept / reordered,
        new channels (not in the masks) start as good."""
        old = list(self.ch_names)
        pos = {ch: i for i, ch in enumerate(old)}
        src = np.array([pos.get(ch, -1) for ch in ch_names], dtype=int)
        new = src < 0

        def take(a, axis):
            out = np.take(a, np.where(new, 0, src), axis=axis)
            if new.any():
                sl = [slice(None)] * a.ndim
                sl[axis] = new
                out[tuple(sl)] = False
            return out

        for key in ('BCT', 'BC', 'CCT'):
            setattr(self, key, take(np.asarray(getattr(self, key)), 1))
        self.BCmanual = take(np.asarray(self.BCmanual), 0)
        self.ch_names = list(ch_names)
        self.n_channels = len(self.ch_names)

    def _select_times(self, new_times, new_sfreq, resampled=False):
        """Match the sample axis to ``new_times`` (crop, decimate, resample).

        ``resampled=False`` (crop, decimate: samples are kept, not filtered):
        each new sample takes the value of the current sample at its time.
        ``resampled=True``: a new sample is bad if any current sample within
        half a new sample period of it is bad (the nearest one if none is)."""
        old_t = np.asarray(self.times, dtype=float)
        new_t = np.asarray(new_times, dtype=float)
        tol = 0.25 / float(self.sfreq)
        near = np.clip(np.searchsorted(old_t, new_t), 1, old_t.size - 1)
        near = np.where(np.abs(old_t[near - 1] - new_t) <= np.abs(old_t[near] - new_t), near - 1, near)
        if not resampled:
            if not np.all(np.abs(old_t[near] - new_t) <= tol):
                raise ValueError("new sample times are not a subset of the current ones")
            a, b = near, near + 1
        else:
            # window [t - half, t + half): a sample exactly on a boundary
            # belongs to the later new sample, so none is lost
            half = 0.5 / float(new_sfreq)
            a = np.searchsorted(old_t, new_t - half - tol, side='left')
            b = np.searchsorted(old_t, new_t + half - tol, side='right')
            empty = b <= a
            a = np.where(empty, near, a)
            b = np.where(empty, near + 1, b)

        def take(m):
            m = np.asarray(m, dtype=bool)
            cs = np.concatenate([np.zeros(m.shape[:-1] + (1,), dtype=np.int64),
                                 np.cumsum(m, axis=-1, dtype=np.int64)], axis=-1)
            return (cs[..., b] - cs[..., a]) > 0

        for key in ('BCT', 'BT', 'CCT'):
            setattr(self, key, take(getattr(self, key)))
        self.times = new_t.copy()
        self.n_samples = int(new_t.size)
        self.sfreq = float(new_sfreq)

    def include_short_bad_segments(self, time_limit):
        """Restore very short bad segments in each epoch."""
        bt = self.BT.copy()
        samples_limit = int(np.round(time_limit*self.sfreq))
        for ep in range(self.n_epochs): 
            bt_ep = self.BT[ep,:,:]
            bt_ep, _ = include_short_bad_segments(bt_ep.flatten(), samples_limit)
            bt[ep,:,:] = bt_ep            
        self.set_bt(bt)
              
    def reject_short_good_segments(self, time_limit):
        """Reject very short good intervals in each epoch."""
        bt = self.BT.copy()
        samples_limit = int(np.round(time_limit*self.sfreq))
        for ep in range(self.n_epochs): 
            bt_ep = self.BT[ep,:,:]
            bt_ep, _ = reject_short_good_segments(bt_ep.flatten(), samples_limit)
            bt[ep,:,:] = bt_ep            
        self.set_bt(bt)

    
    def mask_bad_segments(self, time_mask):
        """Expand bad segments in each epoch by a temporal buffer."""
        bt = self.BT.copy()
        mask_samples = int(np.round(time_mask*self.sfreq))
        for ep in range(self.n_epochs): 
            bt_ep = self.BT[ep,:,:]
            bt_ep, _ = mask_bad_segments(bt_ep.flatten(), mask_samples)
            bt[ep,:,:] = bt_ep  
        self.set_bt(bt)

    def define_bcbt(self, keep_rejected_previous=None, plot_rejection_matrix=False):
        """Recompute epoch-wise ``BC`` and ``BT`` masks from ``BCT``.

        Parameters
        ----------
        keep_rejected_previous : {'bt', 'bc'} | None, default=None
            Preserve previously rejected times or channels before recomputing
            (``bcbt_method='fix'`` only; ignored with a warning otherwise).
        plot_rejection_matrix : bool, default=False
            If True, display the resulting artifact structure figure.

        Returns
        -------
        None
        """
        
        print('Identifying bad samples and channels...')

        # Select algorithm and compute BC/BT
        method = self.params.get('bcbt_method', 'functional')
        if method == 'functional':
            if keep_rejected_previous is not None:
                # not supported by the fixed-point method (forced bad times /
                # channels are handled by the provenance layers, see
                # docs/pipeline.md, section 3); it used to be ignored silently
                warnings.warn("keep_rejected_previous is ignored with bcbt_method='functional' "
                              "(only manual bad channels, BCmanual, are kept)", stacklevel=2)
            # without the active (flat) reference channels (apice.reference)
            bc, bt, _ = _ref.derive(
                define_bcbt_functional, self, self.BCT, self.BCmanual,
                self.params['thresh_bad_times'],
                self.params['thresh_bad_channels'],
            )
        else:
            if keep_rejected_previous == 'bt':
                bt_pre = self.BT == 1
            else:
                bt_pre = None
            if keep_rejected_previous == 'bc':
                bc_pre = self.BC == 1
            else:
                bc_pre = None
            bc, bt, _ = _ref.derive(
                define_bcbt_fix, self, self.BCT, self.BCmanual,
                self.params['thresh_bad_times'],
                self.params['thresh_bad_channels'],
                bt=bt_pre, bc=bc_pre,
            )

        for ep in range(self.n_epochs): 
            bt_ep = bt[ep,0,:]
            bt_ep = np.reshape(bt_ep, np.size(bt_ep))
            
            # Remove too short artifacts
            samples_limit = int(np.round(self.params['min_bad_time']*self.sfreq))
            bt_ep, _ = include_short_bad_segments(bt_ep, samples_limit)
            
            # Mask around short artifacts
            mask_samples = int(np.round(self.params['mask_time']*self.sfreq))
            bt_ep, _ = mask_bad_segments(bt_ep, mask_samples)
            
            # Remove too short periods with non artifacts
            samples_limit = int(np.round(self.params['min_good_time']*self.sfreq))
            bt_ep, _ = reject_short_good_segments(bt_ep, samples_limit)
            
            bt[ep,0,:] = bt_ep

        # manual bad channels and "good" overrides (provenance layers)
        if hasattr(self, 'BCgood'):
            bc = np.asarray(bc, bool).reshape(self.n_epochs, self.n_channels, 1)
            bc = (bc & ~self.BCgood[None, :, None]) | np.asarray(self.BCmanual, bool).reshape(1, -1, 1)
        bc = _ref.without_reference(self, np.asarray(bc, bool).reshape(self.n_epochs, self.n_channels, 1))

        # Update rejected data (active reference channels: never bad, BCT = bad times)
        self.set_bc(bc)
        self.set_bt(bt)
        _ref.enforce(self)
        
        # Display rejected data
        self.display_rejected_data()
        print('\n\nSUMMARY: Artifacts')
        print(self.print_summary())
        print('\n')

        # Plot rejection matrix
        if plot_rejection_matrix:
            self.plot_artifact_structure(artifact='all')
       

    def display_rejected_data(self): 
        """Print summary percentages of rejected data across epochs."""
        print(f"Total BAD TIMES __________________________________ {np.sum(self.BT[:]) / (self.n_epochs * self.n_samples) * 100:.2f}%")
        print(f"Total BAD CHANNELS per epoch _____________________ {np.sum(self.BC[:]) / (self.n_epochs *self.n_channels) * 100:.2f}%")
        print(f"Total BAD CHANNELS _______________________________ {np.sum(np.all(self.BC, axis=0)) / self.n_channels * 100:.2f}%")
            


    def plot_artifact_structure(self, artifact='all',time_step=50, color_scheme='turbo'):
        """Plot current epoch artifact masks.

        Parameters
        ----------
        artifact : {'all', 'BCT', 'BT', 'BC', 'BE'}, default='all'
            Artifact layer to display.
        time_step : int, default=50
            Tick spacing for the x-axis.
        color_scheme : str, default='turbo'
            Matplotlib colormap name.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Artifact structure figure.
        """
        
        return plot_artifact_structure(self.times, self.ch_names, self.BCT, bc=self.BC, bt=self.BT, be=self.BE,
                       artifact=artifact, time_step=time_step, color_scheme=color_scheme,
                       thresh_bad_channels=self._thresh('thresh_bad_channels'),
                       thresh_bad_times=self._thresh('thresh_bad_times'))

    def plot_bad_channels_bar(self):
        """Bar plot of bad-data percentage per channel, excluding bad-time samples.

        For each channel the percentage is computed over samples where ``BT``
        is False across all epochs.  A horizontal line marks the final
        ``thresh_bad_channels`` threshold.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Bar chart figure.
        """
        import matplotlib.pyplot as plt

        # Good-time mask: BT shape is (n_epochs, 1, n_samples) → (n_epochs, n_samples)
        idx_good = self.BT[:, 0, :] == False  # noqa: E712  shape: (n_epochs, n_samples)
        n_good = idx_good.sum()

        pct = np.array([
            self.BCT[:, i, :][idx_good].sum() / n_good * 100 if n_good > 0 else 0.0
            for i in range(self.n_channels)
        ])

        fig, ax = plt.subplots(figsize=(max(8, self.n_channels * 0.15), 4))
        ax.bar(np.arange(self.n_channels), pct, color='steelblue', width=0.8)
        thresh = self._thresh('thresh_bad_channels') * 100
        ax.axhline(thresh, color='red', linestyle='--', linewidth=1.2,
                   label=f'Threshold ({thresh:.0f}%)')
        ax.set_xticks(np.arange(self.n_channels))
        ax.set_xticklabels(self.ch_names, rotation=90, fontsize=5)
        ax.set_xlabel('Channel')
        ax.set_ylabel('Bad data (%)')
        ax.set_title('Percentage of bad data per channel (excluding bad times)')
        ax.legend()
        fig.tight_layout()
        return fig

    def plot_bad_times_line(self):
        """Line plot of bad-channel percentage at each sample, concatenated across epochs.

        For each epoch, the per-sample bad-channel percentage is computed
        excluding channels flagged as bad (``BC == True``) in that epoch.
        The epoch vectors are concatenated into one continuous signal and
        vertical dashed lines mark the epoch boundaries.  A horizontal line
        marks the final ``thresh_bad_times`` threshold.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Line plot figure.
        """
        import matplotlib.pyplot as plt

        pct_all = []
        for ep in range(self.n_epochs):
            good_ch = self.BC[ep, :, 0] == False  # noqa: E712
            n_good_ch = good_ch.sum()
            if n_good_ch > 0:
                pct_ep = self.BCT[ep, good_ch, :].sum(axis=0) / n_good_ch * 100
            else:
                pct_ep = np.zeros(self.n_samples)
            pct_all.append(pct_ep)

        pct_concat = np.concatenate(pct_all)
        x = np.arange(len(pct_concat))

        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(x, pct_concat, color='steelblue', linewidth=0.8)
        ax.fill_between(x, pct_concat, alpha=0.3, color='steelblue')

        # Vertical lines at epoch boundaries
        for ep in range(1, self.n_epochs):
            ax.axvline(ep * self.n_samples, color='gray', linestyle=':', linewidth=0.8)

        thresh = self._thresh('thresh_bad_times') * 100
        ax.axhline(thresh, color='red', linestyle='--', linewidth=1.2,
                   label=f'Threshold ({thresh:.0f}%)')

        # X-axis ticks at epoch centres labelled by epoch number
        centres = np.arange(self.n_epochs) * self.n_samples + self.n_samples // 2
        ax.set_xticks(centres)
        ax.set_xticklabels(np.arange(self.n_epochs))
        ax.set_xlabel('Epoch #')
        ax.set_ylabel('Bad channels (%)')
        ax.set_title('Percentage of bad channels over time (excluding bad channels)')
        ax.legend()
        fig.tight_layout()
        return fig


