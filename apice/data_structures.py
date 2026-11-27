"""Data containers extending MNE objects with APICE artifact structures.

This module defines ``RawAPICE`` and ``EpochsAPICE`` wrappers that attach
artifact masks, detection/correction utilities, and export helpers.
"""

# Import necessary modules
import json

import mne  
from mne.io import BaseRaw
from mne import BaseEpochs
import numpy as np 
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone


# Import specific modules from your project's modules
from apice.utils import (print_header, get_onset_and_duration, get_cfg)
from apice.artifacts_structure import ArtifactsEpochs, ArtifactsRaw
from apice.artifacts_rejection import run_algorithms
from apice import epochs_rejection
from apice.artifacts_correction import (TargetPCA, ChannelsSphericalSplineInterpolation, SegmentSphericalSplineInterpolation)


def _error_if_change_data_shape():
    """Helper to prevent in-place data shape changes that would break artifact masks."""
    raise RuntimeError("Methods that modify the _data shape directly are not allowed in RawAPICE or EpochsAPICE. Use RawAPICE.to_mne_raw() to convert to a standard MNE Raw object, apply modifications, and then wrap it back into RawAPICE.")

def _warning_if_change_data_shape():
    """Warn that APICE wrappers do not support MNE-style in-place shape changes."""
    print(
        "Warning: unlike the corresponding MNE Raw methods, APICE wrappers do not "
        "apply data-shape changes in place. Shape-changing operations would break "
        "the artifact masks, so they are routed through RawAPICE.to_mne_raw() or "
        "left unimplemented until the masks can be transferred safely."
    )

# %% CLASSES TO MANIPULATE THE RAW AND EPOCH DATA WITH THE ARTIFACTS REJECTION MATRICES

class RawAPICE(mne.io.RawArray):
    """Raw EEG container with APICE artifact matrices and utilities.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Source raw recording copied into this wrapper.
    verbose : bool | str | int | None, default=None
        MNE verbosity setting.
    bt_label : str, default='badtime'
        Annotation label interpreted as bad-time segments.
    bct_label : str, default='artifact'
        Annotation label interpreted as bad-channel-time segments.
    cct_label : str, default='corrected'
        Annotation label interpreted as corrected segments.
    **kwargs
        Additional parameters passed to ``ArtifactsRaw``.
    """

    def __init__(self, raw: BaseRaw, verbose=None,
                 bt_label='badtime', bct_label='artifact', cct_label='corrected',
                 **kwargs):
        """Initialize a ``RawAPICE`` object from an MNE raw object.

        Parameters
        ----------
        raw : mne.io.BaseRaw
            Source raw object.
        verbose : bool | str | int | None, default=None
            MNE verbosity setting.
        bt_label : str, default='badtime'
            Annotation description used for bad times.
        bct_label : str, default='artifact'
            Annotation description used for bad channel-time samples.
        cct_label : str, default='corrected'
            Annotation description used for corrected samples.
        **kwargs
            Additional arguments forwarded to ``ArtifactsRaw``.

        Returns
        -------
        None
        """
        if not isinstance(raw, BaseRaw):
            raise TypeError(f"Expected a BaseRaw instance, got {type(raw)}")

        # Ensure data is loaded before copying internal state
        if not raw.preload:
            raw.load_data()

        # Copy the internal MNE infrastructure from the source object
        super().__init__(raw._data.copy(), raw.info.copy(), raw.first_samp, verbose=verbose)

        # Set annotations. Annotations attached to a Raw already have onsets
        # in Raw-time coordinates (first_time included). If the source has no
        # meas_date, set one first and re-anchor the annotations on it without
        # shifting them; passing them with orig_time=None would make MNE add
        # first_time a second time.
        annotations = raw.annotations.copy()
        if self.info['meas_date'] is None:
            self.set_meas_date(datetime.now(tz=timezone.utc))
            annotations = mne.Annotations(
                onset=annotations.onset,
                duration=annotations.duration,
                description=annotations.description,
                ch_names=annotations.ch_names,
                orig_time=self.info['meas_date'],
            )
        self.set_annotations(annotations)

        # Set projectors if any
        self._projector = raw._projector

        # Initialize artifacts structure
        self.artifacts = ArtifactsRaw(self, **kwargs)
        self.annotations_to_rejection_matrix(bt_label=bt_label, bct_label=bct_label, cct_label=cct_label)
        self.remove_artifacts_annotations(bt_label=bt_label, bct_label=bct_label, cct_label=cct_label)
        self.define_bcbt()

    def update_artifacts_params(self, **kwargs):
        """Update artifact parameter values in-place.

        Parameters
        ----------
        **kwargs
            Parameter names and values accepted by ``self.artifacts``.

        Returns
        -------
        None
        """
        self.artifacts.update_params(**kwargs)

    def compute_psd(self, *args, **kwargs):
        """Compute power spectral density using a temporary MNE raw object.

        Parameters
        ----------
        *args
            Positional arguments forwarded to ``mne.io.Raw.compute_psd``.
        **kwargs
            Keyword arguments forwarded to ``mne.io.Raw.compute_psd``.

        Returns
        -------
        spectrum : mne.time_frequency.Spectrum
            PSD result returned by MNE.
        """
        tmp_raw = mne.io.RawArray(
            self._data.copy(),
            self.info.copy(),
            first_samp=self.first_samp,
            verbose=False,
        )
        tmp_raw.set_annotations(self.annotations.copy())
        tmp_raw.info['bads'] = self.info['bads'].copy()
        return tmp_raw.compute_psd(*args, **kwargs)

    def get_data_size(self):
        """Return dimensions of the wrapped raw recording.

        Returns
        -------
        n_channels : int
            Number of channels.
        n_samples : int
            Number of samples.
        n_epochs : int
            Always ``1`` for continuous raw data.
        """
        n_channels = len(self.ch_names)
        n_samples = len(self.times)
        n_epochs = 1  # For Raw data, we consider it as one continuous segment
        return n_channels, n_samples, n_epochs

    def export(self, full_path, overwrite=False):
        """Export raw data to FIF after writing artifact annotations.

        Parameters
        ----------
        full_path : str | pathlib.Path
            Full path to the output file, including filename and extension.
        overwrite : bool, default=True
            If True, overwrite existing files.

        Returns
        -------
        None
        """
        # rejection matrix to annotations, only for the saved file: the
        # in-memory object keeps its annotations and bads (otherwise the
        # 'artifact' / 'badtime' / 'corrected' annotations stayed and could be
        # picked up as events by events_from_annotations(regexp=...))
        annotations_backup = self.annotations.copy()
        bads_backup = list(self.info['bads'])
        try:
            self.annotate_bads(channels=True, times=True, data=True, corrected=True)
            full_path = Path(full_path)
            self.save(full_path, overwrite=overwrite)
        finally:
            self.set_annotations(annotations_backup)
            self.info['bads'] = bads_backup

    def bc_to_bads(self):
        """Copy bad-channel flags from artifact masks into ``info['bads']``.

        Returns
        -------
        None
        """
        bad_channels_idx = np.where(self.artifacts.BC[:, 0])[0].astype(int)
        bad_channels = [self.ch_names[i] for i in bad_channels_idx]
        bad_channels_idx_manual = np.where(self.artifacts.BCmanual)[0].astype(int)
        bad_channels_manual = [self.ch_names[i] for i in bad_channels_idx_manual]
        bad_channels = self.info['bads'].copy() + bad_channels + bad_channels_manual
        self.info['bads'] = list(set(bad_channels))
        
    def annotate_bads(self, channels=True, times=True, data=True, corrected=True, bt_labels='badtime', bct_labels='artifact', cct_labels='corrected'):
        """Write artifact masks into MNE annotations.

        Parameters
        ----------
        channels : bool, default=True
            If True, copy bad channels to ``info['bads']``.
        times : bool, default=True
            If True, annotate bad-time segments from ``BT``.
        data : bool, default=True
            If True, annotate bad channel-time segments from ``BCT``.
        corrected : bool, default=True
            If True, annotate corrected channel-time segments from ``CCT``.
        bt_labels : str, default='badtime'
            Description label for bad-time annotations.
        bct_labels : str, default='artifact'
            Description label for bad channel-time annotations.
        cct_labels : str, default='corrected'
            Description label for corrected annotations.

        Returns
        -------
        None
            Updates ``self.annotations`` in place.
        """

        # Extract raw data dimensions
        n_channels, n_samples, n_epochs = self.get_data_size()

        # Annotate bad channels if specified and the artifact attribute exists
        if channels:
            self.bc_to_bads()

        # Keep annotation timing consistent even when first_samp != 0.
        # MNE expects onsets in Raw-time coordinates, i.e. relative to first_time.
        onset_offset = float(self.first_time)

        # Start from existing non-artifact annotations and append fresh artifact ones.
        self.remove_artifacts_annotations(
            bt_label=bt_labels,
            bct_label=bct_labels,
            cct_label=cct_labels,
        )
        annotations = self.annotations.copy()

        # Ensure orig_time is aligned with this Raw object.
        if annotations.orig_time is None:
            annotations = mne.Annotations(
                onset=list(annotations.onset),
                duration=list(annotations.duration),
                description=list(annotations.description),
                ch_names=list(annotations.ch_names),
                orig_time=self.info['meas_date'],
            )

        # Annotate bad times if specified
        if times and np.sum(self.artifacts.BT):
            onset, duration = get_onset_and_duration(self.artifacts.BT[0, :], self.times)
            onset = onset + onset_offset
            annotations.append(onset=onset, duration=duration, description=bt_labels)

        # Annotate bad data if specified
        if data and np.sum(self.artifacts.BCT):
            for el in np.arange(n_channels):
                bt_cha = np.asarray(self.artifacts.BCT[el, :], dtype=int)
                onset, duration = get_onset_and_duration(bt_cha, self.times)
                onset = onset + onset_offset
                description = [bct_labels] * len(onset)
                ch_names = [(self.ch_names[el],)] * len(onset)
                annotations.append(onset=onset, duration=duration, description=description, ch_names=ch_names)

        # Annotate corrected artifacts if specified 
        if corrected and np.sum(self.artifacts.CCT):
            for el in np.arange(n_channels):
                CCT = np.asarray(self.artifacts.CCT[el, :], dtype=int)
                onset, duration = get_onset_and_duration(CCT, self.times)
                onset = onset + onset_offset
                description = [cct_labels] * len(onset)
                ch_names = [(self.ch_names[el],)] * len(onset)
                annotations.append(onset=onset, duration=duration, description=description, ch_names=ch_names)

        self.set_annotations(annotations)


    def annotations_to_rejection_matrix(self, bt_label='badtime', bct_label='artifact', cct_label='corrected') -> None:
        """Populate artifact masks from existing annotations.

        Parameters
        ----------
        bt_label : str, default='badtime'
            Annotation description interpreted as bad-time intervals.
        bct_label : str, default='artifact'
            Annotation description interpreted as bad channel-time intervals.
        cct_label : str, default='corrected'
            Annotation description interpreted as corrected intervals.

        Returns
        -------
        None
            Updates ``self.artifacts`` masks in place.
        """

        print("Converting annotations to artifacts matrix")

        # Convert annotations to a DataFrame for easier manipulation
        annotations_df = self.annotations.to_data_frame(time_format=None)
        if 'ch_names' not in annotations_df.columns:
            annotations_df['ch_names'] = [[] for _ in range(len(annotations_df))]

        # Get time vector and channel list from the raw data structure.
        # self.times starts at 0.0 regardless of first_samp.
        # Annotation onsets are stored in absolute time (first_time already
        # added by annotate_bads), so we subtract first_time before mapping
        # back to sample indices.  np.round is used instead of np.searchsorted
        # to avoid off-by-one errors from floating-point accumulation.
        t = self.times
        dt = np.mean(np.diff(t))
        first_time = float(self.first_time)
        ch_names = np.asarray(self.info['ch_names'])

        def _onsets_to_indices(onsets, durations):
            """Convert absolute-time onsets/durations to (start, end) index pairs."""
            onsets_rel = np.asarray(onsets) - first_time - t[0]
            starts = np.round(onsets_rel / dt).astype(int)
            ends   = np.round((onsets_rel + np.asarray(durations)) / dt).astype(int)
            return starts, ends

        # BC — load bad channels from info['bads'], skipping any name not
        # present in ch_names (e.g. a reference electrode excluded from data).
        bad_channel_indices = np.array(
            [np.where(ch_names == el)[0][0]
             for el in self.info['bads'] if el in ch_names],
            dtype=int,
        )
        self.artifacts.BC[bad_channel_indices, 0] = True

        # BT
        bad_time = annotations_df[annotations_df['description'] == bt_label].reset_index(drop=True)
        if len(bad_time):
            starts, ends = _onsets_to_indices(bad_time['onset'], bad_time['duration'])
            for start, end in zip(starts, ends):
                self.artifacts.BT[0, start:end] = True

        def _annotation_channel_indices(chs):
            """Channel indices of one annotation: all channels if it has none,
            every listed channel otherwise (names absent from the data are skipped)."""
            if isinstance(chs, str):
                chs = (chs,)
            chs = tuple(chs) if chs is not None else ()
            if len(chs) == 0:
                return np.arange(len(ch_names))
            return np.array([np.where(ch_names == ch)[0][0] for ch in chs if ch in ch_names], dtype=int)

        # BCT
        bad_data = annotations_df[annotations_df['description'] == bct_label].reset_index(drop=True)
        if len(bad_data):
            starts, ends = _onsets_to_indices(bad_data['onset'], bad_data['duration'])
            for chs, start, end in zip(bad_data['ch_names'], starts, ends):
                self.artifacts.BCT[_annotation_channel_indices(chs), max(start, 0):end] = True

        # CCT
        corrected_data = annotations_df[annotations_df['description'] == cct_label].reset_index(drop=True)
        if len(corrected_data):
            starts, ends = _onsets_to_indices(corrected_data['onset'], corrected_data['duration'])
            for chs, start, end in zip(corrected_data['ch_names'], starts, ends):
                self.artifacts.CCT[_annotation_channel_indices(chs), max(start, 0):end] = True

    def remove_artifacts_annotations(self, bt_label='badtime', bct_label='artifact', cct_label='corrected') -> None:
        """Remove artifact-related annotations from the raw object.

        Parameters
        ----------
        bt_label : str, default='badtime'
            Label for bad-time annotations.
        bct_label : str, default='artifact'
            Label for bad channel-time annotations.
        cct_label : str, default='corrected'
            Label for corrected annotations.

        Returns
        -------
        None
        """

        print("Removing artifact-related annotations")

        # get the annotations description as a list        
        annotations_description = self.annotations.description.copy()

        indexes_to_remove = [i for i, desc in enumerate(annotations_description) if desc in [bt_label, bct_label, cct_label]]
        indexes_to_remove = np.array(indexes_to_remove)

        # remove the annotations with the specified descriptions
        if len(indexes_to_remove) > 0:
            self.annotations.delete(indexes_to_remove)
        
    
    def segment_continuous_data(self, 
                                events,
                                event_id,
                                epoching_kwargs={}
                                ):
        """Create ``EpochsAPICE`` from continuous data and transfer masks.

        Parameters
        ----------
        events : numpy.ndarray
            MNE events array.
        event_id : dict | int | list
            Event selection passed to ``mne.Epochs``.
        epoching_kwargs : dict, default={}
            Additional keyword arguments for ``mne.Epochs``.

        Returns
        -------
        epochs : EpochsAPICE
            Epoched data with artifact masks derived from raw masks.
        """
        
        # Print a header for the segmentation process
        print_header('SEGMENTING CONTINUOUS DATA', separator='=')

        # Create epochs from the continuous raw data using the extracted events
        epochs = mne.Epochs(self, 
                            events=events, 
                            event_id=event_id, 
                            **epoching_kwargs,
                            )
                
        # Apply MNE's own rejection now, so that the retained epochs and their
        # events are final (with preload=False, len(epochs) is not defined
        # before this in recent MNE versions).
        epochs.drop_bad(verbose=False)

        # Raw sample index of every epoch sample. epochs.events holds the
        # events of the retained epochs only; epochs.times already accounts
        # for tmin and for decimation (decim / lowpass-based resampling), so
        # this maps each epoch sample to the raw sample it was taken from.
        # np.round avoids off-by-one errors from floating-point times.
        sfreq_raw = self.info['sfreq']
        offsets = np.round(epochs.times * sfreq_raw).astype(int)
        onsets = epochs.events[:, 0].astype(int) - int(self.first_samp)
        n_raw_samples = self.n_times

        # Initialize artifact structures in the epochs
        n_epochs = len(epochs)
        epochs = EpochsAPICE(epochs)

        # Update the artifact structures with information from the raw data
        epochs.artifacts.BCmanual = self.artifacts.BCmanual.copy()
        bt_raw = np.reshape(self.artifacts.BT, (1, n_raw_samples))
        for ep in np.arange(n_epochs):
            idx = onsets[ep] + offsets

            # Guard against epochs that clip the edge of the recording.
            # Such epochs should already have been dropped by mne.Epochs.
            if idx[0] < 0 or idx[-1] >= n_raw_samples:
                print(f"Warning: epoch {ep} samples [{idx[0]}, {idx[-1]}] are out of raw bounds "
                      f"[0, {n_raw_samples}). Skipping artifact copy.")
                continue

            epochs.artifacts.BCT[ep] = self.artifacts.BCT[:, idx]
            epochs.artifacts.CCT[ep] = self.artifacts.CCT[:, idx]
            epochs.artifacts.BT[ep] = bt_raw[:, idx]
            # BC is channel-level (not time-varying within epoch) — copy once per epoch
            epochs.artifacts.BC[ep]  = self.artifacts.BC

        return epochs
    

    def plot_percentage_of_bad_data_across_sensors(self):
        """Plot topographic percentage of bad data per channel.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Generated topomap figure.
        """
        from matplotlib import pyplot as plt

        # Get the percentage of bad data per electrodes
        data = []
        for i, ch in enumerate(self.ch_names):
            idx_t = self.artifacts.BT[0, :]==False
            n_bads = np.sum(self.artifacts.BCT[i, idx_t])
            n_per = (n_bads / np.sum(idx_t)) * 100
            data.append(n_per)
        
        # Create a figure explicitly
        fig, ax = plt.subplots()
        
        # Plot the topomap
        im, _ = mne.viz.plot_topomap(data, self.info, 
                            ch_type='eeg', 
                            names=self.ch_names, 
                            size=4, 
                            cmap='viridis',
                            axes=ax,
                            show=False)

        # Add a colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Percentage of bad data (%)')  # More descriptive label

        # Return the figure instead of the image
        return fig
    
    def plot_artifact_structure(self, artifact='all',time_step=50, color_scheme='turbo'):
        """Plot raw artifact masks.

        Parameters
        ----------
        artifact : {'all', 'BCT', 'BT', 'BC', 'BE'}, default='all'
            Artifact layer to display.
        time_step : int, default=50
            Tick spacing for x-axis labels.
        color_scheme : str, default='turbo'
            Matplotlib colormap.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Artifact heatmap figure.
        """
        return self.artifacts.plot_artifact_structure(artifact=artifact, time_step=time_step, color_scheme=color_scheme)

    def plot_bad_channels_bar(self):
        """Bar plot of bad-data percentage per channel, excluding bad-time samples.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Bar chart figure.
        """
        return self.artifacts.plot_bad_channels_bar()

    def plot_bad_times_line(self):
        """Line plot of bad-channel percentage at each time sample, excluding bad channels.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Line plot figure.
        """
        return self.artifacts.plot_bad_times_line()

    def run_algorithms(self, cfg_algorithms, force_cfg=False, l_freq=None, h_freq=None):
        """Run configured detection/rejection algorithms on this raw object.

        Parameters
        ----------
        cfg_algorithms : dict
            Algorithm configuration dictionary.
        force_cfg : bool, default=False
            If True, bypass safety checks for ``update_artifacts`` flags.
        l_freq : float | None, default=None
            Optional high-pass cutoff used before running algorithms.
        h_freq : float | None, default=None
            Optional low-pass cutoff used before running algorithms.


        Returns
        -------
        None
        """
        run_algorithms(self, cfg_algorithms, force_cfg=force_cfg, l_freq=l_freq, h_freq=h_freq)

    def define_bcbt(self, keep_rejected_previous=None, plot_rejection_matrix=False):
        """Recompute ``BC`` and ``BT`` masks from current ``BCT``.

        Parameters
        ----------
        keep_rejected_previous : {'bt', 'bc'} | None, default=None
            Preserve previous bad-time or bad-channel flags.
        plot_rejection_matrix : bool, default=False
            If True, display the artifact matrix plot.

        Returns
        -------
        None
        """
        self.artifacts.define_bcbt(keep_rejected_previous=keep_rejected_previous, plot_rejection_matrix=plot_rejection_matrix)   

    def detect_bad_channels(self, cfg=None, l_freq=None, h_freq=None):
        """Detect bad channels using the configured or default pipeline.

        Parameters
        ----------
        cfg : None | str | pathlib.Path | dict, default=None
            Custom configuration source. ``None`` loads package defaults.
        l_freq : float | None, default=None
            Optional high-pass cutoff used before running algorithms.
        h_freq : float | None, default=None
            Optional low-pass cutoff used before running algorithms.

        Returns
        -------
        None
        """
        cfg_bad_channels_detection = get_cfg(cfg, 'detect_bad_channels_config.json')
        self.run_algorithms(cfg_bad_channels_detection, l_freq=l_freq, h_freq=h_freq)

    def detect_glitches(self, cfg=None, l_freq=None, h_freq=None):
        """Detect glitches using the configured or default pipeline.

        Parameters
        ----------
        cfg : None | str | pathlib.Path | dict, default=None
            Custom configuration source. ``None`` loads package defaults.
        l_freq : float | None, default=None
            Optional high-pass cutoff used before running algorithms.
        h_freq : float | None, default=None
            Optional low-pass cutoff used before running algorithms.

        Returns
        -------
        None
        """
        cfg_glitches_detection = get_cfg(cfg, 'detect_artifacts_glitches_config.json')
        self.run_algorithms(cfg_glitches_detection, l_freq=l_freq, h_freq=h_freq)
        
    def detect_artifacts(self, cfg=None, l_freq=None, h_freq=None):
        """Detect artifacts using the configured or default pipeline.

        Parameters
        ----------
        cfg : None | str | pathlib.Path | dict, default=None
            Custom configuration source. ``None`` loads package defaults.
        l_freq : float | None, default=None
            Optional high-pass cutoff used before running algorithms.
        h_freq : float | None, default=None
            Optional low-pass cutoff used before running algorithms.

        Returns
        -------
        None
        """
        cfg_artifacts_detection = get_cfg(cfg, 'detect_artifacts_motion_config.json')  # the pipeline default; 'detect_artifacts_all_config.json' did not exist
        self.run_algorithms(cfg_artifacts_detection, l_freq=l_freq, h_freq=h_freq)
        
    def correct_target_pca(self, cfg=None):
        """Apply target PCA artifact correction.

        Parameters
        ----------
        cfg : None | str | pathlib.Path | dict, default=None
            Correction configuration. ``None`` loads package defaults.

        Returns
        -------
        None
        """
        cfg_target_pca = get_cfg(cfg, 'correction_target_pca_config.json')
        targetPCA = TargetPCA(**cfg_target_pca)
        targetPCA.correct(self)
        self.define_bcbt()

    def correct_spline_segments(self, cfg=None):
        """Apply segment-wise spherical spline interpolation correction.

        Parameters
        ----------
        cfg : None | str | pathlib.Path | dict, default=None
            Correction configuration. ``None`` loads package defaults.

        Returns
        -------
        None
        """
        cfg_spline_segments = get_cfg(cfg, 'correction_spline_segments_config.json')
        spline_segm = SegmentSphericalSplineInterpolation(**cfg_spline_segments)
        spline_segm.correct(self)
        self.define_bcbt()

    def correct_spline_channels(self, cfg=None):
        """Apply channel-wise spherical spline interpolation correction.

        Parameters
        ----------
        cfg : None | str | pathlib.Path | dict, default=None
            Correction configuration. ``None`` loads package defaults.

        Returns
        -------
        None
        """
        cfg_spline_channels = get_cfg(cfg, 'correction_spline_channels_config.json')
        spline_chan = ChannelsSphericalSplineInterpolation(**cfg_spline_channels)
        spline_chan.correct(self)
        self.define_bcbt()

    def to_mne_raw(self, annotate_channels=True, annotate_times=True, annotate_data=True, annotate_corrected=True):
        """Return a plain MNE ``RawArray`` copy without APICE wrapper state.

        Parameters
        ----------
        annotate_channels : bool, default=True
            If True, propagate bad channels to ``info['bads']`` before export.
        annotate_times : bool, default=True
            If True, write bad-time annotations.
        annotate_data : bool, default=True
            If True, write bad channel-time annotations.
        annotate_corrected : bool, default=True
            If True, write corrected-data annotations.

        Returns
        -------
        raw_noart : mne.io.RawArray
            MNE raw object containing data and annotations only.
        """
        if any([annotate_channels, annotate_times, annotate_data, annotate_corrected]):
            self.annotate_bads(channels=annotate_channels, times=annotate_times, data=annotate_data, corrected=annotate_corrected)
        raw_noart = mne.io.RawArray(self._data.copy(), self.info.copy(), self.first_samp, verbose="WARNING")
        raw_noart.set_annotations(self.annotations.copy())
        raw_noart._projector = self._projector  # Copy projectors if any
        return raw_noart

    def deal_with_reference_channels(self, reference_channels):
        """Ensure reference channels are handled consistently in masks.

        Parameters
        ----------
        reference_channels : list of str | None
            Channel names that should not be marked as globally bad channels.

        Returns
        -------
        None
        """
        if reference_channels is not None:
            idx_reference_channels = [self.ch_names.index(ch) for ch in reference_channels if ch in self.ch_names]
            if len(idx_reference_channels) > 0:
                self.artifacts.BC[idx_reference_channels, 0] = False
                self.artifacts.BCT[idx_reference_channels, :] = False
                bt = np.asarray(self.artifacts.BT[0, :], dtype=bool)
                self.artifacts.BCT[np.ix_(idx_reference_channels, bt)] = True

    def add_channels(self, *args, **kwargs):
        _warning_if_change_data_shape()
        params_bcbt = self.artifacts.params.copy()
        raw = self.to_mne_raw()
        raw.add_channels(*args, **kwargs)
        return RawAPICE(raw, **params_bcbt)
    
    def add_reference_channels(self, *args, **kwargs):
        _warning_if_change_data_shape()
        params_bcbt = self.artifacts.params.copy()
        raw = self.to_mne_raw()
        raw.add_reference_channels(*args, **kwargs)
        return RawAPICE(raw, **params_bcbt)

    def crop(self, *args, **kwargs):
        _warning_if_change_data_shape()
        params_bcbt = self.artifacts.params.copy()
        raw = self.to_mne_raw()
        raw.crop(*args, **kwargs)
        return RawAPICE(raw, **params_bcbt)

    def crop_by_annotations(self, *args, **kwargs):
        _warning_if_change_data_shape()
        params_bcbt = self.artifacts.params.copy()
        raw = self.to_mne_raw()
        raw.crop_by_annotations(*args, **kwargs)
        return RawAPICE(raw, **params_bcbt)

    def drop_channels(self, *args, **kwargs):
        _warning_if_change_data_shape()
        params_bcbt = self.artifacts.params.copy()
        raw = self.to_mne_raw()
        raw.drop_channels(*args, **kwargs)
        return RawAPICE(raw, **params_bcbt)

    def pick(self, *args, **kwargs):
        _warning_if_change_data_shape()
        params_bcbt = self.artifacts.params.copy()
        raw = self.to_mne_raw()
        raw.pick(*args, **kwargs)
        return RawAPICE(raw, **params_bcbt)

    def pick_channels(self, *args, **kwargs):
        _warning_if_change_data_shape()
        params_bcbt = self.artifacts.params.copy()
        raw = self.to_mne_raw()
        raw.pick_channels(*args, **kwargs)
        return RawAPICE(raw, **params_bcbt)

    def pick_types(self, *args, **kwargs):
        _warning_if_change_data_shape()
        params_bcbt = self.artifacts.params.copy()
        raw = self.to_mne_raw()
        raw.pick_types(*args, **kwargs)
        return RawAPICE(raw, **params_bcbt)

    def reorder_channels(self, *args, **kwargs):
        _warning_if_change_data_shape()
        params_bcbt = self.artifacts.params.copy()
        raw = self.to_mne_raw()
        raw.reorder_channels(*args, **kwargs)
        return RawAPICE(raw, **params_bcbt)

    def resample(self, *args, **kwargs):
        _warning_if_change_data_shape()
        params_bcbt = self.artifacts.params.copy()
        raw = self.to_mne_raw()
        raw.resample(*args, **kwargs)
        return RawAPICE(raw, **params_bcbt)

# %% UTILITY FUNCTIONS FOR EPOCHS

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


class EpochsAPICE(mne.EpochsArray):
    """Epoched EEG container with APICE artifact matrices and utilities.

    Parameters
    ----------
    epochs : mne.BaseEpochs
        Source epoched recording copied into this wrapper.
    verbose : bool | str | int | None, default=None
        MNE verbosity setting.
    **kwargs
        Additional parameters passed to ``ArtifactsEpochs``.
    """
    
    def __init__(self, epochs: BaseEpochs, verbose=None, **kwargs):
        """Initialize an ``EpochsAPICE`` object from an MNE epochs object.

        Parameters
        ----------
        epochs : mne.BaseEpochs
            Source epochs object.
        verbose : bool | str | int | None, default=None
            MNE verbosity setting.
        **kwargs
            Additional arguments forwarded to ``ArtifactsEpochs``.

        Returns
        -------
        None
        """
        if not isinstance(epochs, BaseEpochs):
            raise TypeError(f"Expected a BaseEpochs instance, got {type(epochs)}")

        print('Initializing EpochsAPICE...')

        # Ensure data is loaded
        epochs.load_data()
        data = epochs.get_data().copy()  # (n_epochs, n_channels, n_times)

        super().__init__(
            data=data,
            info=epochs.info.copy(),
            events=epochs.events.copy(),
            event_id=epochs.event_id.copy(),
            tmin=epochs.tmin,
            baseline=epochs.baseline,
            reject=None,
            flat=None,
            proj=False,                         # projectors copied manually below
            on_missing='ignore',
            drop_log=epochs.drop_log,
            metadata=epochs.metadata.copy() if epochs.metadata is not None else None,
            selection=epochs.selection.copy(),
            verbose=verbose,
        )


        # Copy projectors if any
        self._projector = epochs._projector

        # Copy annotations — mne.EpochsArray.__init__ resets _annotations to None,
        # but mne.Epochs(raw, ...) populates _annotations with the raw annotations
        # cropped to each epoch window. Restore them so callers can inspect them.
        src_annotations = getattr(epochs, '_annotations', None)
        if src_annotations is not None:
            self._annotations = src_annotations.copy()

        # Store source type for traceability
        self._source_type = type(epochs).__name__

        # Initialize artifacts structure
        self.artifacts = ArtifactsEpochs(self, **kwargs)
        self.define_bcbt()

    # ------------------------------------------------------------------
    # MNE operations that change epochs, channels or samples also update
    # the artifact masks (bug review #11). Epoch selection (epochs[...],
    # drop, drop_bad, equalize_event_counts) goes through _getitem; channel
    # pick / drop / reorder through _pick_drop_channels.
    # ------------------------------------------------------------------

    def _getitem(self, item, reason="IGNORED", copy=True, drop_event_id=True,
                 select_data=True, return_indices=False):
        n_before = len(self.events)
        inst, idx = super()._getitem(item, reason=reason, copy=copy, drop_event_id=drop_event_id,
                                     select_data=select_data, return_indices=True)
        if getattr(inst, 'artifacts', None) is not None:
            # idx can be an index array, a boolean mask, a slice or an int
            inst.artifacts._select_epochs(np.atleast_1d(np.arange(n_before)[idx]))
        return (inst, idx) if return_indices else inst

    def _pick_drop_channels(self, idx, *, verbose=None):
        out = super()._pick_drop_channels(idx, verbose=verbose)
        if getattr(self, 'artifacts', None) is not None:
            self.artifacts._select_channels(self.ch_names)
        return out

    def add_channels(self, add_list, force_update_info=False):
        out = super().add_channels(add_list, force_update_info=force_update_info)
        if getattr(self, 'artifacts', None) is not None:
            self.artifacts._select_channels(self.ch_names)
        return out

    def _sync_artifact_times(self, resampled=False):
        if getattr(self, 'artifacts', None) is not None:
            self.artifacts._select_times(self.times, self.info['sfreq'], resampled=resampled)

    def crop(self, *args, **kwargs):
        out = super().crop(*args, **kwargs)
        self._sync_artifact_times()
        return out

    def decimate(self, *args, **kwargs):
        out = super().decimate(*args, **kwargs)
        self._sync_artifact_times()
        return out

    def resample(self, *args, **kwargs):
        out = super().resample(*args, **kwargs)
        self._sync_artifact_times(resampled=True)
        return out

    def update_artifacts_params(self, **kwargs):
        """Update artifact parameter values in-place.

        Parameters
        ----------
        **kwargs
            Parameter names and values accepted by ``self.artifacts``.

        Returns
        -------
        None
        """
        self.artifacts.update_params(**kwargs)

    def get_data_size(self):
        """Return dimensions of the wrapped epochs object.

        Returns
        -------
        n_channels : int
            Number of channels.
        n_samples : int
            Number of samples per epoch.
        n_epochs : int
            Number of epochs.
        """
        n_channels = len(self.ch_names)
        n_samples = len(self.times)
        n_epochs = len(self.events)
        return n_channels, n_samples, n_epochs

    def rejection_matrix_to_data_frame(self):
        """Convert artifact masks to a long-form dataframe.

        Returns
        -------
        artifacts_df : pandas.DataFrame
            DataFrame with columns ``epoch``, ``ch_names``, ``description``,
            ``onset``, ``duration``, and ``reason``.  The ``reason`` column
            is populated only for ``badepoch`` rows and contains a
            semicolon-separated string of the criterion labels that flagged
            the epoch (e.g. ``'artifacts;distance'``).
        """

        rows = []

        # BCT
        for ep in np.arange(np.shape(self.artifacts.BCT)[0]):
            for el in np.arange(np.shape(self.artifacts.BCT)[1]):
                onset, duration = get_onset_and_duration(self.artifacts.BCT[ep, el, :], self.times)
                if len(onset) > 0:
                    for i in range(len(onset)):
                        rows.append({
                            'epoch': ep,
                            'ch_names': self.ch_names[el],
                            'description': 'artifact',
                            'onset': onset[i],
                            'duration': duration[i],
                            'reason': pd.NA,
                        })

        # BC
        for ep in np.arange(np.shape(self.artifacts.BC)[0]):
            for el in np.arange(np.shape(self.artifacts.BC)[1]):
                if self.artifacts.BC[ep, el, 0]:
                    rows.append({
                        'epoch': ep,
                        'ch_names': self.ch_names[el],
                        'description': 'badchannel',
                        'onset': np.nan,
                        'duration': np.nan,
                        'reason': pd.NA,
                    })

        # BE
        for ep in np.arange(np.shape(self.artifacts.BE)[0]):
            if self.artifacts.BE[ep]:
                reason_str = ';'.join(sorted(self.artifacts.rejection_reasons[ep])) if self.artifacts.rejection_reasons[ep] else ''
                rows.append({
                    'epoch': ep,
                    'ch_names': pd.NA,
                    'description': 'badepoch',
                    'onset': np.nan,
                    'duration': np.nan,
                    'reason': reason_str,
                })

        # BT
        for ep in np.arange(np.shape(self.artifacts.BT)[0]):
            onset, duration = get_onset_and_duration(self.artifacts.BT[ep, 0, :], self.times)
            if len(onset) > 0:
                for i in range(len(onset)):
                    rows.append({
                        'epoch': ep,
                        'ch_names': pd.NA,
                        'description': 'badtime',
                        'onset': onset[i],
                        'duration': duration[i],
                        'reason': pd.NA,
                    })

        # CCT
        for ep in np.arange(np.shape(self.artifacts.CCT)[0]):
            for el in np.arange(np.shape(self.artifacts.CCT)[1]):
                onset, duration = get_onset_and_duration(self.artifacts.CCT[ep, el, :], self.times)
                if len(onset) > 0:
                    for i in range(len(onset)):
                        rows.append({
                            'epoch': ep,
                            'ch_names': self.ch_names[el],
                            'description': 'corrected',
                            'onset': onset[i],
                            'duration': duration[i],
                            'reason': pd.NA,
                        })

        return pd.DataFrame.from_records(
            rows,
            columns=['epoch', 'ch_names', 'description', 'onset', 'duration', 'reason'],
        )

    def dataframe_to_rejection_matrix(self, artifacts_df):
        """Populate artifact masks from a dataframe representation.

        Parameters
        ----------
        artifacts_df : pandas.DataFrame
            DataFrame with artifact annotations per epoch/channel/time.

        Returns
        -------
        None
            Updates artifact matrices in place.
        """
        
        if 'ch_names' not in artifacts_df.columns:
            artifacts_df['ch_names'] = None 
        if 'epoch' not in artifacts_df.columns:
            artifacts_df['epoch'] = None

        # Get time vector and channel list from the raw data structure
        t = self.times
        dt = np.mean(np.diff(t))  # sample period in seconds
        ch_names = np.asarray(self.ch_names)

        # Get data size information from the custom Raw object
        n_channels, n_samples, n_epochs = self.get_data_size()

        # Build channel-name → index map once (avoids repeated np.where scans)
        ch_idx_map = {ch: i for i, ch in enumerate(ch_names)}

        # BC — single filter, then fully-vectorized fancy indexing (no Python loop)
        bc_rows = artifacts_df[artifacts_df['description'] == 'badchannel']
        if len(bc_rows) > 0:
            ep_idx = bc_rows['epoch'].values.astype(int)
            ch_idx = np.array([ch_idx_map[ch] for ch in bc_rows['ch_names'].values])
            self.artifacts.BC[ep_idx, ch_idx, :] = True

        # BT — single filter, loop over matched rows only
        bt_rows = artifacts_df[artifacts_df['description'] == 'badtime']
        if len(bt_rows) > 0:
            ep_idx = bt_rows['epoch'].values.astype(int)
            starts = np.round((bt_rows['onset'].values - t[0]) / dt).astype(int)
            ends = np.round((bt_rows['onset'].values + bt_rows['duration'].values - t[0]) / dt).astype(int)
            for ep, start, end in zip(ep_idx, starts, ends):
                self.artifacts.BT[ep, :, start:end] = True

        # BCT — single filter, loop over matched rows only
        bct_rows = artifacts_df[artifacts_df['description'] == 'artifact']
        if len(bct_rows) > 0:
            ep_idx = bct_rows['epoch'].values.astype(int)
            starts = np.round((bct_rows['onset'].values - t[0]) / dt).astype(int)
            ends = np.round((bct_rows['onset'].values + bct_rows['duration'].values - t[0]) / dt).astype(int)
            ch_idx = np.array([ch_idx_map[ch] for ch in bct_rows['ch_names'].values])
            for ep, el, start, end in zip(ep_idx, ch_idx, starts, ends):
                self.artifacts.BCT[ep, el, start:end] = True

        # CCT — single filter, loop over matched rows only
        cct_rows = artifacts_df[artifacts_df['description'] == 'corrected']
        if len(cct_rows) > 0:
            ep_idx = cct_rows['epoch'].values.astype(int)
            starts = np.round((cct_rows['onset'].values - t[0]) / dt).astype(int)
            ends = np.round((cct_rows['onset'].values + cct_rows['duration'].values - t[0]) / dt).astype(int)
            ch_idx = np.array([ch_idx_map[ch] for ch in cct_rows['ch_names'].values])
            for ep, el, start, end in zip(ep_idx, ch_idx, starts, ends):
                self.artifacts.CCT[ep, el, start:end] = True

        # BE — single filter, loop over matched rows only
        has_reason_col = 'reason' in artifacts_df.columns
        be_rows = artifacts_df[artifacts_df['description'] == 'badepoch']
        for _, row in be_rows.iterrows():
            ep = int(row['epoch'])
            self.artifacts.BE[ep] = True
            if has_reason_col:
                reason_str = row['reason']
                if pd.notna(reason_str) and reason_str != '':
                    self.artifacts.rejection_reasons[ep] = set(reason_str.split(';'))
                else:
                    self.artifacts.rejection_reasons[ep] = {'unknown'}
            else:
                self.artifacts.rejection_reasons[ep] = {'unknown'}

        # Normalize BE shape to (n_epochs,) consistent with set_be()
        self.artifacts.BE = self.artifacts.BE.flatten()


    def run_algorithms(self, cfg_algorithms):
        """Run configured detection/rejection algorithms on this epochs object.

        Parameters
        ----------
        cfg_algorithms : dict
            Algorithm configuration dictionary.

        Returns
        -------
        None
        """
        run_algorithms(self, cfg_algorithms)

    def define_bcbt(self, keep_rejected_previous=None, plot_rejection_matrix=False):
        """Recompute ``BC`` and ``BT`` masks from current ``BCT``.

        Parameters
        ----------
        keep_rejected_previous : {'bt', 'bc'} | None, default=None
            Preserve previous bad-time or bad-channel flags.
        plot_rejection_matrix : bool, default=False
            If True, display the artifact matrix plot.

        Returns
        -------
        None
        """
        self.artifacts.define_bcbt(keep_rejected_previous=keep_rejected_previous, plot_rejection_matrix=plot_rejection_matrix)   

    def detect_bad_channels(self, cfg=None):
        """Detect bad channels using the configured or default pipeline.

        Parameters
        ----------
        cfg : None | str | pathlib.Path | dict, default=None
            Custom configuration source. ``None`` loads package defaults.

        Returns
        -------
        None
        """
        cfg_bad_channels_detection = get_cfg(cfg, 'detect_bad_channels_config.json')
        self.run_algorithms(cfg_bad_channels_detection)

    def detect_glitches(self, cfg=None):
        """Detect glitches using the configured or default pipeline.

        Parameters
        ----------
        cfg : None | str | pathlib.Path | dict, default=None
            Custom configuration source. ``None`` loads package defaults.

        Returns
        -------
        None
        """
        cfg_glitches_detection = get_cfg(cfg, 'detect_artifacts_glitches_config.json')
        self.run_algorithms(cfg_glitches_detection)
        
    def detect_artifacts(self, cfg=None):
        """Detect artifacts using the configured or default pipeline.

        Parameters
        ----------
        cfg : None | str | pathlib.Path | dict, default=None
            Custom configuration source. ``None`` loads package defaults.

        Returns
        -------
        None
        """
        cfg_artifacts_detection = get_cfg(cfg, 'detect_artifacts_motion_config.json')  # the pipeline default; 'detect_artifacts_all_config.json' did not exist
        self.run_algorithms(cfg_artifacts_detection)
        
    def correct_target_pca(self, cfg=None):
        """Apply target PCA artifact correction.

        Parameters
        ----------
        cfg : None | str | pathlib.Path | dict, default=None
            Correction configuration. ``None`` loads package defaults.

        Returns
        -------
        None
        """
        cfg_target_pca = get_cfg(cfg, 'correction_target_pca_config.json')
        targetPCA = TargetPCA(**cfg_target_pca)
        targetPCA.correct(self)
        self.define_bcbt()

    def correct_spline_segments(self, cfg=None):
        """Apply segment-wise spherical spline interpolation correction.

        Parameters
        ----------
        cfg : None | str | pathlib.Path | dict, default=None
            Correction configuration. ``None`` loads package defaults.

        Returns
        -------
        None
        """
        cfg_spline_segments = get_cfg(cfg, 'correction_spline_segments_config.json')
        spline_segm = SegmentSphericalSplineInterpolation(**cfg_spline_segments)
        spline_segm.correct(self)
        self.define_bcbt()

    def correct_spline_channels(self, cfg=None):
        """Apply channel-wise spherical spline interpolation correction.

        Parameters
        ----------
        cfg : None | str | pathlib.Path | dict, default=None
            Correction configuration. ``None`` loads package defaults.

        Returns
        -------
        None
        """
        cfg_spline_channels = get_cfg(cfg, 'correction_spline_channels_config.json')
        spline_chan = ChannelsSphericalSplineInterpolation(**cfg_spline_channels)
        spline_chan.correct(self)
        self.define_bcbt()

    def normalize(self, by_epochs='single', by_channels='all', where=None,
                  mean_value=0, std_value=None, rescale=None):
        """Normalize epoch data in place.

        Parameters
        ----------
        by_epochs : {'single', 'all'}, default='single'
            If ``'single'``, statistics are computed independently per epoch.
            If ``'all'``, data from all epochs are pooled.
        by_channels : {'single', 'all'}, default='all'
            If ``'single'``, statistics are computed independently per channel.
            If ``'all'``, data from all channels are pooled.
        where : list of float | None, default=None
            ``[tmin, tmax]`` window in seconds used to compute statistics.
            If ``None``, the full epoch duration is used.
        mean_value : float | numpy.ndarray | None, default=0
            Value to subtract.  If ``None``, the mean is computed from the
            data.  Default ``0`` leaves the mean unchanged.
        std_value : float | numpy.ndarray | None, default=None
            Divisor.  If ``None``, the standard deviation is computed from
            the data.
        rescale : bool | None, default=None
            If ``True``, rescale after normalization so the global standard
            deviation matches the original data.

        Returns
        -------
        None
        """
        normalize_epochs(self, by_epochs=by_epochs, by_channels=by_channels,
                         where=where, mean_value=mean_value,
                         std_value=std_value, rescale=rescale)

    def define_bad_epochs(self, bad_data = 1, bad_time = 0, bad_channel = 0.3, lim_dist=2, lim_gfp=2):
        """Run all bad-epoch criteria and update ``BE``.

        See :func:`apice.epochs_rejection.define_bad_epochs`.
        """
        epochs_rejection.define_bad_epochs(self, self.artifacts, bad_data=bad_data, bad_time=bad_time,
                                           bad_channel=bad_channel, lim_dist=lim_dist, lim_gfp=lim_gfp)

    def _update_rejection_reasons(self, be_vector, reason, keeppre):
        """Update per-epoch rejection reasons (see ``epochs_rejection.update_rejection_reasons``)."""
        epochs_rejection.update_rejection_reasons(self.artifacts, be_vector, reason, keeppre)

    def define_bad_epochs_artifacts(self, bad_data = 1, bad_time = 0, bad_channel = 0.3,
                        tmin=None, tmax=None, keeppre=True):
        """Flag bad epochs using artifact-mask proportions.

        See :func:`apice.epochs_rejection.define_bad_epochs_artifacts`.
        """
        return epochs_rejection.define_bad_epochs_artifacts(
            self, self.artifacts, bad_data=bad_data, bad_time=bad_time, bad_channel=bad_channel,
            tmin=tmin, tmax=tmax, keeppre=keeppre)

    def define_bad_epochs_dist(self, 
                            lim_dist = 2, lim_bad_time_dist = None, lim_mean_dist = None, lim_max_dist=None, 
                            relative=True, maxloops=1, where=[], rmvmean=False, normdist=True,
                            l_freq_filter=None, h_freq_filter=None, keeppre=True):
        """Flag bad epochs using distance to the average ERP.

        See :func:`apice.epochs_rejection.define_bad_epochs_dist`.
        """
        return epochs_rejection.define_bad_epochs_dist(
            self, self.artifacts, lim_dist=lim_dist, lim_bad_time_dist=lim_bad_time_dist,
            lim_mean_dist=lim_mean_dist, lim_max_dist=lim_max_dist, relative=relative, maxloops=maxloops,
            where=where, rmvmean=rmvmean, normdist=normdist, l_freq_filter=l_freq_filter,
            h_freq_filter=h_freq_filter, keeppre=keeppre)

    def define_bad_epochs_gfp(self, 
                            lim_gfp = 2, lim_bad_time_gfp = None, lim_mean_gfp = None, lim_max_gfp=None, 
                            relative=True, maxloops=1, where=[],
                            l_freq_filter=None, h_freq_filter=None, keeppre=True):
        """Flag bad epochs using global field power (GFP) criteria.

        See :func:`apice.epochs_rejection.define_bad_epochs_gfp`.
        """
        return epochs_rejection.define_bad_epochs_gfp(
            self, self.artifacts, lim_gfp=lim_gfp, lim_bad_time_gfp=lim_bad_time_gfp,
            lim_mean_gfp=lim_mean_gfp, lim_max_gfp=lim_max_gfp, relative=relative, maxloops=maxloops,
            where=where, l_freq_filter=l_freq_filter, h_freq_filter=h_freq_filter, keeppre=keeppre)

    def define_bad_epochs_manual(self, bad_epochs, rejection_reason='manual', keeppre=True):
        """Flag bad epochs using an arbitrary boolean vector.

        See :func:`apice.epochs_rejection.define_bad_epochs_manual`.
        """
        return epochs_rejection.define_bad_epochs_manual(self.artifacts, bad_epochs,
                                                         rejection_reason=rejection_reason, keeppre=keeppre)

    def remove_bad_epochs(self, reasons=None):
        """Drop bad epochs and synchronize artifact matrices.

        Parameters
        ----------
        reasons : str | list of str | None, default=None
            If ``None``, remove all epochs flagged as bad (``BE == True``).
            Otherwise, remove only epochs whose rejection reasons include at
            least one of the specified labels (e.g. ``'artifacts'``,
            ``'distance'``, ``'gfp'``).  Epochs not matching the filter are
            left untouched even if ``BE`` is True.

        Returns
        -------
        None
            Removes rows corresponding to rejected epochs from data and masks.
        """

        to_drop = epochs_rejection.epochs_to_remove(self.artifacts, reasons)
        # Drop the selected epochs; the artifact matrices follow (_getitem)
        self.drop(np.asarray(to_drop, dtype=bool), reason='bad epoch')


    def export(self, full_path, overwrite=False):
        """Export epochs to FIF and artifact annotations to CSV.

        Parameters
        ----------
        full_path : str | pathlib.Path
            Full path to the output file, including filename.

        Returns
        -------
        None
        """
        # the extension must be .fif or no extension (in which case .fif will be added)
        if not str(full_path).endswith('.fif'):
            full_path = str(full_path) + '.fif'
        
        # if the extension is not .fif, raise an error        
        if not str(full_path).endswith('.fif'):
            raise ValueError('The output file must have a .fif extension or no extension.')

        # get the artifacts in a dataframe
        artifacts_df = self.rejection_matrix_to_data_frame()

        full_path = Path(full_path)
        parent_dir = full_path.parent
        file_name = full_path.stem
        epochs_fullpath = parent_dir / (file_name + '.fif')
        art_fullpath = parent_dir / (file_name + '-artifacts.csv')

        # check before writing anything, so a refused export leaves no half-written output
        if art_fullpath.exists() and not overwrite:
            raise FileExistsError(f"The artifact file {art_fullpath} already exists. Set overwrite=True to overwrite it.")

        # Save the epochs and the artifacts information in a csv file in the output directory
        print('\nExporting epochs...')
        parent_dir.mkdir(parents=True, exist_ok=True)

        # the artifacts attribute is removed only while saving, and always restored
        artifacts_backup = self.artifacts
        delattr(self, 'artifacts')
        try:
            self.save(epochs_fullpath, overwrite=overwrite)
        finally:
            self.artifacts = artifacts_backup
        print(f"Epochs saved at {epochs_fullpath}.")

        artifacts_df.to_csv(art_fullpath, index=False)
        print(f"\nEpochs artifacts information saved at {art_fullpath}.")
        
    def deal_with_reference_channels(self, reference_channels):
        """Ensure reference channels are handled consistently in epoch masks.

        See :func:`apice.epochs_rejection.deal_with_reference_channels`.
        """
        epochs_rejection.deal_with_reference_channels(self, self.artifacts, reference_channels)

    def plot_percentage_of_bad_data_across_sensors(self):
        """Plot topographic percentage of bad data per channel across epochs.

        See :func:`apice.epochs_rejection.plot_percentage_of_bad_data_across_sensors`.
        """
        return epochs_rejection.plot_percentage_of_bad_data_across_sensors(self, self.artifacts)

    def plot_artifact_structure(self, artifact='all',time_step=50, color_scheme='turbo'):
        """Plot epoch artifact masks.

        Parameters
        ----------
        artifact : {'all', 'BCT', 'BT', 'BC', 'BE'}, default='all'
            Artifact layer to display.
        time_step : int, default=50
            Tick spacing for x-axis labels.
        color_scheme : str, default='turbo'
            Matplotlib colormap.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Artifact heatmap figure.
        """
        return self.artifacts.plot_artifact_structure(artifact=artifact, time_step=time_step, color_scheme=color_scheme)

    def plot_bad_channels_bar(self):
        """Bar plot of bad-data percentage per channel, excluding bad-time samples.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Bar chart figure.
        """
        return self.artifacts.plot_bad_channels_bar()

    def plot_bad_times_line(self):
        """Line plot of bad-channel percentage per sample, concatenated across epochs.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Line plot figure.
        """
        return self.artifacts.plot_bad_times_line()

    def plot_rejection_summary(self):
        """Visualize epoch rejection with per-epoch rejection reasons.

        See :func:`apice.epochs_rejection.plot_rejection_summary`.
        """
        return epochs_rejection.plot_rejection_summary(self.artifacts)
