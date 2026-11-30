"""Bad-epoch criteria, epoch normalization and epoch plots on (epochs, artifacts).

Functions of an MNE epochs object and its ``ArtifactsEpochs``, called by the
``ArtifactsEpochs`` methods.
"""

import numpy as np
import mne

from apice.utils import get_data_size


def update_rejection_reasons(art, be_vector, reason, keeppre):
    """Update per-epoch rejection reasons.

    Parameters
    ----------
    art : ArtifactsEpochs
    be_vector : numpy.ndarray
        Boolean vector of length ``n_epochs``; True = epoch rejected by this
        criterion.
    reason : str
        Label identifying the criterion (e.g. ``'artifacts'``, ``'distance'``,
        ``'gfp'``).
    keeppre : bool
        When False, reset all existing reasons before recording the new ones
        (consistent with the ``set_be`` overwrite semantics).
    """
    n_epochs = len(art.rejection_reasons)
    be_vector = np.reshape(be_vector, n_epochs)
    if not keeppre:
        art.rejection_reasons = [set() for _ in range(n_epochs)]
    for ep, flagged in enumerate(be_vector):
        if flagged:
            art.rejection_reasons[ep].add(reason)


def define_bad_epochs(epochs, art, bad_data=1, bad_time=0, bad_channel=0.3, lim_dist=2, lim_gfp=2):
    """Run all bad-epoch criteria and update ``art.BE`` (see the single criteria)."""
    define_bad_epochs_artifacts(epochs, art, bad_data=bad_data, bad_time=bad_time,
                                bad_channel=bad_channel, keeppre=False)
    if lim_dist is not None:
        define_bad_epochs_dist(epochs, art, lim_dist=lim_dist, keeppre=True)
    if lim_gfp is not None:
        define_bad_epochs_gfp(epochs, art, lim_gfp=lim_gfp, keeppre=True)


def define_bad_epochs_artifacts(epochs, art, bad_data=1, bad_time=0, bad_channel=0.3,
                                tmin=None, tmax=None, keeppre=True):
    """Flag bad epochs using artifact-mask proportions.

    Parameters
    ----------
    bad_data : float, default=1
        Maximum allowed ``BCT`` proportion per epoch.
    bad_time : float, default=0
        Maximum allowed ``BT`` proportion per epoch.
    bad_channel : float, default=0.3
        Maximum allowed ``BC`` proportion per epoch.
    tmin, tmax : float | None
        Evaluation window (seconds). None (or an empty list, for backward
        compatibility) uses the first / last epoch sample; ``0`` is valid.
    keeppre : bool, default=True
        If True, keep previously flagged bad epochs.

    Returns
    -------
    bad_epochs : numpy.ndarray
        Boolean vector indicating epochs flagged by this criterion.
    """
    print('\nIdentifying bad epochs based on the amount of bad data...')
    n_electrodes, n_samples, n_epochs = get_data_size(epochs)
    times = epochs.times
    if tmin is None or (isinstance(tmin, (list, tuple)) and len(tmin) == 0):
        tmin = times[0]
    if tmax is None or (isinstance(tmax, (list, tuple)) and len(tmax) == 0):
        tmax = times[-1]
    idx_t = (times >= tmin) & (times <= tmax)
    n_samples = np.sum(idx_t)

    bct, bt, bc = art.BCT, art.BT, art.BC
    TOT = np.empty((n_epochs, 3))
    TOT[:] = np.nan
    TOT[:, 0] = np.sum(np.sum(bct[:, :, idx_t], axis=1), axis=1) / (n_samples * n_electrodes)
    TOT[:, 1] = np.squeeze(np.sum(bt[:, :, idx_t], axis=2) / n_samples)
    TOT[:, 2] = np.squeeze(np.sum(bc, axis=1) / n_electrodes)

    thresh = [bad_data, bad_time, bad_channel]
    R = TOT > np.tile(thresh, [n_epochs, 1])
    bad_epochs = np.any(R, axis=1)

    be_old = art.BE.copy()
    if keeppre:
        art.update_be(bad_epochs)
    else:
        art.set_be(bad_epochs)

    be_new = np.logical_and(bad_epochs.ravel(), be_old.ravel() == False)  # noqa: E712
    print('--> Rejected epochs by this algorithm: {:n} out of {:n} ({:.1%})'.format(np.sum(bad_epochs), n_epochs, np.sum(bad_epochs) / n_epochs))
    print('    --> BCT threshold {:.2f}: {:n} ({:.1%})'.format(thresh[0], np.sum(R[:, 0]), np.sum(R[:, 0]) / n_epochs))
    print('    --> BT threshold {:.2f}: {:n} ({:.1%})'.format(thresh[1], np.sum(R[:, 1]), np.sum(R[:, 1]) / n_epochs))
    print('    --> BC threshold {:.2f}: {:n} ({:.1%})'.format(thresh[2], np.sum(R[:, 2]), np.sum(R[:, 2]) / n_epochs))
    print('--> Total rejected epochs:             {:n} out of {:n} ({:.1%})'.format(np.sum(art.BE[:]), n_epochs, np.sum(art.BE[:]) / n_epochs))
    print('--> New rejected epochs:               {:n} out of {:n} ({:.1%})'.format(np.sum(be_new), n_epochs, np.sum(be_new) / n_epochs))

    update_rejection_reasons(art, bad_epochs, 'artifacts', keeppre)
    return bad_epochs


def define_bad_epochs_dist(epochs, art, lim_dist=2, lim_bad_time_dist=None, lim_mean_dist=None,
                           lim_max_dist=None, relative=True, maxloops=1, where=[], rmvmean=False,
                           normdist=True, l_freq_filter=None, h_freq_filter=None, keeppre=True):
    """Flag bad epochs using the distance to the average ERP.

    Parameters
    ----------
    lim_dist : float, default=2
        Main distance threshold.
    lim_bad_time_dist : float | None, default=None
        Threshold on the proportion of samples above the distance threshold
        (None: 100 ms; 0 disables it).
    lim_mean_dist, lim_max_dist : float | None
        Thresholds on the mean / maximum distance per epoch.
    relative : bool, default=True
        If True, derive thresholds from data percentiles.
    maxloops : int, default=1
        Maximum iterative rejection loops.
    where : list, default=[]
        Time window ``[tmin, tmax]`` in seconds.
    rmvmean : bool, default=False
        If True, remove the per-channel temporal mean before the distance.
    normdist : bool, default=True
        If True, z-normalize distances across samples.
    l_freq_filter, h_freq_filter : float | None
        Optional pre-filtering.
    keeppre : bool, default=True
        If True, keep previously rejected epochs.

    Returns
    -------
    be_dist : numpy.ndarray
        Boolean vector indicating epochs rejected by distance criteria.
    """
    print('\nIdentifying bad epochs based on the distance to the average ERP...')
    times = epochs.times
    if lim_bad_time_dist is None:
        lim_bad_time_dist = 0.10 / (times[-1] - times[0])  # 100 ms
    if not where:
        where = [times[0], times[-1]]

    n_electrodes, n_samples, n_epochs = get_data_size(epochs)
    be_dist = np.full(n_epochs, False)
    if n_epochs > 1:
        epochs_ = epochs.copy()
        if keeppre:
            be_old = np.reshape(art.BE.copy(), n_epochs)
        else:
            be_old = np.full(n_epochs, False)
        if l_freq_filter or h_freq_filter:
            epochs_.filter(l_freq_filter, h_freq_filter)
        epochs_.set_eeg_reference(ref_channels='average')
        data = epochs_._data.copy()
        data_avg = epochs_._data.copy()
        data_avg[art.BCT == True] = np.nan  # noqa: E712
        el_bad = np.reshape(np.all(art.BC, axis=0), n_electrodes)
        data = data[:, ~el_bad, :]
        data_avg = data_avg[:, ~el_bad, :]
        idxtime = np.logical_and(times >= where[0], times <= where[1])
        n_smpl = np.sum(idxtime)
        data = data[:, :, idxtime]
        data_avg = data_avg[:, :, idxtime]
        if rmvmean:
            data = data - np.nanmean(data, axis=2, keepdims=True)
            data_avg = data_avg - np.nanmean(data_avg, axis=2, keepdims=True)

        be = be_old.copy()
        ok = False
        ci = 1
        be_dist = np.full(n_epochs, False)
        while (not ok) and ci <= maxloops and np.any(~be):
            M = np.nanmean(data_avg[~be, :, :], axis=0)
            # scale the mean to the standard deviations of the single trials
            sdM = np.nanstd(M, axis=1)
            d = np.transpose(data, (1, 2, 0))
            d = np.reshape(d, (np.shape(d)[0], np.shape(d)[1] * np.shape(d)[2]))
            sdD = np.nanstd(d, axis=1)
            M = np.multiply(M, np.tile(sdD[:, np.newaxis], (1, np.shape(M)[1])))
            M = np.divide(M, np.tile(sdM[:, np.newaxis], (1, np.shape(M)[1])))
            D = data - np.tile(M[np.newaxis, :, :], (n_epochs, 1, 1))
            D = np.squeeze(np.sqrt(np.sum(np.multiply(D, D), axis=1)))
            D = np.log(D)
            if normdist:
                Dmu = np.mean(D[~be, :], axis=0)
                Dvar = np.std(D[~be, :], axis=0)
                D = D - np.tile(Dmu[np.newaxis, :], (np.shape(D)[0], 1))
                D = np.divide(D, np.tile(Dvar[np.newaxis, :], (np.shape(D)[0], 1)))
            if relative:
                d = D[~be, :]
                perc = np.nanpercentile(d[:], [25, 75], method='midpoint')
                threshD = perc[1] + lim_dist * (perc[1] - perc[0])
            else:
                threshD = lim_dist
            RR = D > threshD
            if lim_bad_time_dist:
                Rt = (np.sum(RR, axis=1) / n_smpl) > lim_bad_time_dist
            else:
                Rt = np.full(n_epochs, False)
            if lim_mean_dist:
                if relative:
                    d = np.mean(D[~be, :], axis=1)
                    perc = np.nanpercentile(d, [25, 75], method='midpoint')
                    threshMeanD = perc[1] + lim_mean_dist * (perc[1] - perc[0])
                else:
                    threshMeanD = lim_mean_dist
                Rmean = np.mean(D, axis=1) > threshMeanD
            else:
                Rmean = np.full(n_epochs, False)
            if lim_max_dist:
                if relative:
                    d = np.max(D[~be, :], axis=1)
                    perc = np.nanpercentile(d, [25, 75], method='midpoint')
                    threshMaxD = perc[1] + lim_max_dist * (perc[1] - perc[0])
                else:
                    threshMaxD = lim_max_dist
                Rmax = np.max(D, axis=1) > threshMaxD
            else:
                Rmax = np.full(n_epochs, False)
            R = np.logical_or(Rmean, Rmax)
            R = np.logical_or(R, Rt)
            if np.all(np.logical_or(R, be) == be):
                ok = True
            be_dist = np.logical_or(be_dist, R)
            be = np.logical_or(be, R)
            ci += 1

        be_new = np.logical_and(be == True, be_old == False)  # noqa: E712
        print('--> Rejected epochs by this algorithm: {:n} out of {:n} ({:.1%})'.format(np.sum(be_dist), n_epochs, np.sum(be_dist) / n_epochs))
        print('--> Total rejected epochs:             {:n} out of {:n} ({:.1%})'.format(np.sum(be), n_epochs, np.sum(be) / n_epochs))
        print('--> New rejected epochs:               {:n} out of {:n} ({:.1%})'.format(np.sum(be_new), n_epochs, np.sum(be_new) / n_epochs))
        if keeppre:
            art.update_be(be)
        else:
            art.set_be(be)

    update_rejection_reasons(art, be_dist, 'distance', keeppre)
    return be_dist


def define_bad_epochs_gfp(epochs, art, lim_gfp=2, lim_bad_time_gfp=None, lim_mean_gfp=None,
                          lim_max_gfp=None, relative=True, maxloops=1, where=[],
                          l_freq_filter=None, h_freq_filter=None, keeppre=True):
    """Flag bad epochs using global field power (GFP) criteria.

    Parameters
    ----------
    lim_gfp : float, default=2
        Main GFP threshold.
    lim_bad_time_gfp : float | None, default=None
        Threshold on the proportion of samples above the GFP threshold
        (None: 100 ms; 0 disables it).
    lim_mean_gfp, lim_max_gfp : float | None
        Thresholds on the mean / maximum GFP per epoch.
    relative : bool, default=True
        If True, derive thresholds from data percentiles.
    maxloops : int, default=1
        Reserved for compatibility with the distance-based interface.
    where : list, default=[]
        Time window ``[tmin, tmax]`` in seconds.
    l_freq_filter, h_freq_filter : float | None
        Optional pre-filtering.
    keeppre : bool, default=True
        If True, keep previously rejected epochs.

    Returns
    -------
    be_gfp : numpy.ndarray
        Boolean vector indicating epochs rejected by GFP criteria.
    """
    print('\nIdentifying bad epochs based on the GFP...')
    times = epochs.times
    if lim_bad_time_gfp is None:
        lim_bad_time_gfp = 0.10 / (times[-1] - times[0])  # 100 ms
    if not where:
        where = [times[0], times[-1]]

    n_electrodes, n_samples, n_epochs = get_data_size(epochs)
    be_gfp = np.full(n_epochs, False)
    if keeppre:
        be_old = np.reshape(art.BE.copy(), n_epochs)
    else:
        be_old = np.full(n_epochs, False)
    if relative and n_epochs > 1 and be_old.all():
        # the relative thresholds come from the good epochs: none are left
        print('--> All epochs are already bad: no reference for the relative GFP thresholds, criterion skipped')
    elif n_epochs > 1:
        epochs_ = epochs.copy()
        if l_freq_filter or h_freq_filter:
            epochs_.filter(l_freq_filter, h_freq_filter)
        epochs_.set_eeg_reference(ref_channels='average')
        data = epochs_._data.copy()
        el_bad = np.reshape(np.all(art.BC, axis=0), n_electrodes)
        data = data[:, ~el_bad, :]
        idxtime = np.logical_and(times >= where[0], times <= where[1])
        n_smpl = np.sum(idxtime)
        data = data[:, :, idxtime]
        GFP = np.log(np.std(data.copy(), axis=1))

        be = be_old.copy()
        be_gfp = np.full(n_epochs, False)
        if relative:
            d = GFP[~be, :]
            perc = np.nanpercentile(d[:], [25, 75], method='midpoint')
            threshGFP = perc[1] + lim_gfp * (perc[1] - perc[0])
        else:
            threshGFP = lim_gfp
        RR = GFP > threshGFP
        if lim_bad_time_gfp:
            Rt = (np.sum(RR, axis=1) / n_smpl) > lim_bad_time_gfp
        else:
            Rt = np.full(n_epochs, False)
        if lim_mean_gfp:
            if relative:
                d = np.mean(GFP[~be, :], axis=1)
                perc = np.nanpercentile(d, [25, 75], method='midpoint')
                threshMeanGFP = perc[1] + lim_mean_gfp * (perc[1] - perc[0])
            else:
                threshMeanGFP = lim_mean_gfp
            Rmean = np.mean(GFP, axis=1) > threshMeanGFP
        else:
            Rmean = np.full(n_epochs, False)
        if lim_max_gfp:
            if relative:
                d = np.max(GFP[~be, :], axis=1)
                perc = np.nanpercentile(d, [25, 75], method='midpoint')
                threshMaxGFP = perc[1] + lim_max_gfp * (perc[1] - perc[0])
            else:
                threshMaxGFP = lim_max_gfp
            Rmax = np.max(GFP, axis=1) > threshMaxGFP
        else:
            Rmax = np.full(n_epochs, False)
        R = np.logical_or(Rmean, Rmax)
        R = np.logical_or(R, Rt)
        be_gfp = np.logical_or(be_gfp, R)
        be = np.logical_or(be, R)

        be_new = np.logical_and(be == True, be_old == False)  # noqa: E712
        print('--> Rejected epochs by this algorithm: {:n} out of {:n} ({:.1%})'.format(np.sum(be_gfp), n_epochs, np.sum(be_gfp) / n_epochs))
        print('--> Total rejected epochs:             {:n} out of {:n} ({:.1%})'.format(np.sum(be), n_epochs, np.sum(be) / n_epochs))
        print('--> New rejected epochs:               {:n} out of {:n} ({:.1%})'.format(np.sum(be_new), n_epochs, np.sum(be_new) / n_epochs))
        if keeppre:
            art.update_be(be)
        else:
            art.set_be(be)

    update_rejection_reasons(art, be_gfp, 'gfp', keeppre)
    return be_gfp


def define_bad_epochs_manual(art, bad_epochs, rejection_reason='manual', keeppre=True):
    """Flag bad epochs using an arbitrary boolean vector (length ``n_epochs``)."""
    bad_epochs = np.asarray(bad_epochs, dtype=bool)
    n_epochs = len(art.BE)
    if bad_epochs.shape[0] != n_epochs:
        raise ValueError(f"bad_epochs length ({bad_epochs.shape[0]}) does not match "
                         f"number of epochs ({n_epochs}).")
    if keeppre:
        art.update_be(bad_epochs)
    else:
        art.set_be(bad_epochs)
    update_rejection_reasons(art, bad_epochs, rejection_reason, keeppre)
    n_flagged = int(np.sum(bad_epochs))
    print(f'\nManual epoch rejection ({rejection_reason!r})...')
    print(f'--> Rejected epochs by this criterion: {n_flagged} out of {n_epochs} ({n_flagged / n_epochs:.1%})')
    print(f'--> Total rejected epochs:             {int(np.sum(art.BE))} out of {n_epochs} ({np.sum(art.BE) / n_epochs:.1%})')
    return bad_epochs


def epochs_to_remove(art, reasons=None):
    """Boolean vector of the epochs to drop: all bad epochs (``BE``), or those
    whose rejection reasons include one of ``reasons``."""
    if reasons is None:
        return np.asarray(art.BE, dtype=bool).copy()
    if isinstance(reasons, str):
        reasons = [reasons]
    reasons = set(reasons)
    return np.array([bool(r & reasons) for r in art.rejection_reasons], dtype=bool)


def deal_with_reference_channels(inst, art, reference_channels):
    """Reference channels are never bad channels; their BCT is bad only at bad times."""
    if reference_channels is None:
        return
    idx = [inst.ch_names.index(ch) for ch in reference_channels if ch in inst.ch_names]
    if not idx:
        return
    if np.ndim(art.BCT) == 2:   # raw
        art.BC[idx, 0] = False
        art.BCT[idx, :] = False
        bt = np.asarray(art.BT[0, :], dtype=bool)
        art.BCT[np.ix_(idx, bt)] = True
    else:                       # epochs
        art.BC[:, idx, 0] = False
        art.BCT[:, idx, :] = False
        for i in range(np.shape(art.BCT)[0]):
            bt = np.asarray(art.BT[i, 0, :], dtype=bool)
            art.BCT[i][np.ix_(idx, bt)] = True


def plot_percentage_of_bad_data_across_sensors(inst, art):
    """Topographic percentage of bad data per channel (bad times excluded)."""
    from matplotlib import pyplot as plt
    data = []
    if np.ndim(art.BCT) == 2:
        idx_t = np.asarray(art.BT, bool).reshape(-1) == False  # noqa: E712
        for i in range(len(inst.ch_names)):
            data.append(np.sum(art.BCT[i, idx_t]) / np.sum(idx_t) * 100)
    else:
        idx_t = art.BT[:, 0, :] == False  # noqa: E712
        for i in range(len(inst.ch_names)):
            data.append(np.sum(art.BCT[:, i, :][idx_t]) / np.sum(idx_t) * 100)
    fig, ax = plt.subplots()
    im, _ = mne.viz.plot_topomap(data, inst.info, ch_type='eeg', names=inst.ch_names, size=4,
                                 cmap='viridis', axes=ax, show=False)
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Percentage of bad data (%)')
    return fig


def plot_rejection_summary(art):
    """Epoch rejection with per-epoch rejection reasons (bar per epoch + reason matrix)."""
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch

    reasons_list = art.rejection_reasons
    n_epochs = len(reasons_list)
    all_reasons = sorted(set().union(*reasons_list)) if any(reasons_list) else []
    is_bad = np.array([bool(r) for r in reasons_list])
    n_bad = int(np.sum(is_bad))

    n_rows = 2 if all_reasons else 1
    fig_width = max(10, n_epochs * 0.12)
    fig, axes = plt.subplots(n_rows, 1, figsize=(fig_width, 3 * n_rows), squeeze=False)

    ax0 = axes[0, 0]
    colors = ['#d62728' if b else '#2ca02c' for b in is_bad]
    ax0.bar(np.arange(n_epochs), is_bad.astype(int), color=colors, width=1.0, linewidth=0)
    ax0.set_xlim(-0.5, n_epochs - 0.5)
    ax0.set_ylim(0, 1.3)
    ax0.set_yticks([0, 1])
    ax0.set_yticklabels(['good', 'bad'])
    ax0.set_xlabel('Epoch index')
    ax0.set_title(f'Epoch rejection summary  —  {n_bad} / {n_epochs} rejected ({n_bad / n_epochs:.1%})')
    ax0.legend(handles=[Patch(facecolor='#d62728', label=f'Rejected ({n_bad})'),
                        Patch(facecolor='#2ca02c', label=f'Good ({n_epochs - n_bad})')],
               loc='upper right', fontsize=8)

    if all_reasons:
        ax1 = axes[1, 0]
        reason_colors = plt.cm.tab10(np.linspace(0, 0.9, len(all_reasons)))
        matrix = np.zeros((len(all_reasons), n_epochs))
        for ep, ep_reasons in enumerate(reasons_list):
            for row_idx, r in enumerate(all_reasons):
                if r in ep_reasons:
                    matrix[row_idx, ep] = row_idx + 1
        ax1.imshow(is_bad[np.newaxis, :].repeat(len(all_reasons), axis=0), aspect='auto', cmap='Greys',
                   vmin=0, vmax=4, interpolation='none')
        for row_idx, r in enumerate(all_reasons):
            flagged = matrix[row_idx, :] > 0
            if flagged.any():
                ax1.scatter(np.where(flagged)[0], np.full(flagged.sum(), row_idx), marker='s',
                            s=max(4, 400 / n_epochs), color=reason_colors[row_idx], zorder=3, label=r)
        ax1.set_xlim(-0.5, n_epochs - 0.5)
        ax1.set_ylim(-0.5, len(all_reasons) - 0.5)
        ax1.set_yticks(range(len(all_reasons)))
        ax1.set_yticklabels(all_reasons)
        ax1.set_xlabel('Epoch index')
        ax1.set_ylabel('Rejection reason')
        ax1.legend(loc='upper right', fontsize=8, title='Reason')

    plt.tight_layout()
    return fig


def normalize_epochs(epochs, by_epochs='single', by_channels='all', where=None,
                     mean_value=0, std_value=None, rescale=None):
    """Normalize epoch data in place.

    Statistics are computed over the specified time window (or the full epoch
    if *where* is ``None``) and applied to the entire epoch duration.

    Parameters
    ----------
    epochs : mne.BaseEpochs
        Epochs object to normalize.  Modified in place.
    by_epochs : {'single', 'all'}, default='single'
        If ``'single'``, statistics are computed independently per epoch.
        If ``'all'``, data from all epochs are pooled before computing
        statistics.
    by_channels : {'single', 'all'}, default='all'
        If ``'single'``, statistics are computed independently per channel.
        If ``'all'``, data from all channels are pooled.
    where : list of float | None, default=None
        ``[tmin, tmax]`` window in seconds used to compute statistics.
        If ``None``, the full epoch duration is used.
    mean_value : float | numpy.ndarray | None, default=0
        Value to subtract.  If ``None``, the mean is computed from the data.
        Default ``0`` leaves the mean unchanged.
    std_value : float | numpy.ndarray | None, default=None
        Divisor.  If ``None``, the standard deviation is computed from the
        data.
    rescale : bool | None, default=None
        If ``True``, rescale after normalization so the global standard
        deviation matches the original data.

    Returns
    -------
    epochs : mne.BaseEpochs
        The same object with normalized ``_data``.
    """
    print('Epoch normalization...')
    print(f' - by_epochs={by_epochs!r}, by_channels={by_channels!r}')

    n_epochs = len(epochs.events)
    n_channels = len(epochs.ch_names)
    n_samples = len(epochs.times)

    if mean_value is None or std_value is None:

        if where is None:
            where = [epochs.times[0], epochs.times[-1]]
        print(f' - Statistics computed over [{where[0]:.3f}, {where[1]:.3f}] s')

        idxtime = np.logical_and(epochs.times >= where[0], epochs.times <= where[1])
        ref_data = epochs._data[:, :, idxtime].copy()  # (n_epochs, n_channels, n_window)

        if by_epochs == 'all':
            # Pool across all epochs: reshape to (n_channels, n_epochs * n_window)
            ref_data_t = np.transpose(ref_data, (1, 0, 2))
            ref_data_t = np.reshape(ref_data_t, (n_channels, -1))
            if by_channels == 'single':
                if mean_value is None:
                    mv = np.nanmean(ref_data_t, axis=1)       # (n_channels,)
                    mean_value = np.tile(mv[np.newaxis, :, np.newaxis], (n_epochs, 1, n_samples))
                if std_value is None:
                    sv = np.nanstd(ref_data_t, axis=1)        # (n_channels,)
                    std_value = np.tile(sv[np.newaxis, :, np.newaxis], (n_epochs, 1, n_samples))
            else:  # by_channels == 'all'
                if mean_value is None:
                    mean_value = float(np.nanmean(ref_data_t))
                if std_value is None:
                    std_value = float(np.nanstd(ref_data_t))

        else:  # by_epochs == 'single'
            if by_channels == 'single':
                if mean_value is None:
                    mv = np.nanmean(ref_data, axis=2)          # (n_epochs, n_channels)
                    mean_value = np.tile(mv[:, :, np.newaxis], (1, 1, n_samples))
                if std_value is None:
                    sv = np.nanstd(ref_data, axis=2)           # (n_epochs, n_channels)
                    std_value = np.tile(sv[:, :, np.newaxis], (1, 1, n_samples))
            else:  # by_channels == 'all'
                ref_flat = np.reshape(ref_data, (n_epochs, -1))  # (n_epochs, n_channels * n_window)
                if mean_value is None:
                    mv = np.nanmean(ref_flat, axis=1)          # (n_epochs,)
                    mean_value = np.tile(mv[:, np.newaxis, np.newaxis], (1, n_channels, n_samples))
                if std_value is None:
                    sv = np.nanstd(ref_flat, axis=1)           # (n_epochs,)
                    std_value = np.tile(sv[:, np.newaxis, np.newaxis], (1, n_channels, n_samples))

    if rescale:
        rescale_value = float(np.std(epochs._data))

    epochs._data = epochs._data - mean_value
    epochs._data = np.divide(epochs._data, std_value)

    if rescale:
        epochs._data = epochs._data * rescale_value

    return epochs
