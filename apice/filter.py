"""Signal filtering utilities for APICE preprocessing.

This module defines a thin wrapper around MNE filtering methods for applying
high-pass and low-pass FIR filters to raw EEG recordings.
It defines also the class filter to remove the 50Hz noise following the zapline introduced by De Chevigne (2020).
"""
import numpy as np
import mne
import matplotlib.pyplot as plt
from scipy import linalg, signal
from joblib import Parallel, delayed

from apice.boundaries import SEGMENT_SKIP, get_segments

#: Padding at segment edges for ``raw.filter``: 'edge' repeats the edge
#: sample, as EEGLAB firfilt does (MNE default: 'reflect_limited').
FILTER_PAD = "edge"

# %% CLASSES
class Filter:
    """Apply low-pass and high-pass filters to MNE raw data.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Raw EEG object to filter in place.
    h_freq : float | None, default=40.0
        Low-pass cutoff frequency in Hz. If ``None`` or falsy, low-pass
        filtering is skipped.
    l_freq : float | None, default=0.1
        High-pass cutoff frequency in Hz. If ``None`` or falsy, high-pass
        filtering is skipped.
    n_jobs : int, default=-1
        Number of parallel jobs passed to MNE filtering.

    Returns
    -------
    None
        Filtering is applied in place to ``raw`` during initialization.
    """
    def __init__(self, raw, h_freq=40.0, l_freq=0.1, n_jobs=-1, skip_by_annotation=SEGMENT_SKIP,
                 pad=None):
        """Initialize filtering and apply configured filters in place.

        Parameters
        ----------
        raw : mne.io.BaseRaw
            Raw EEG object to filter.
        h_freq : float | None, default=40.0
            Low-pass cutoff frequency in Hz.
        l_freq : float | None, default=0.1
            High-pass cutoff frequency in Hz.
        n_jobs : int, default=-1
            Number of parallel jobs used by MNE.
        skip_by_annotation : tuple of str, default=('edge', 'bad_acq_skip')
            Passed to ``raw.filter``: each segment between boundaries
            (``EDGE boundary``) is filtered separately and ``BAD_ACQ_SKIP``
            spans are left out (``apice.boundaries``). EEGLAB-style
            ``boundary`` annotations count only after
            ``apice.boundaries.normalize_boundaries``.
        pad : str | None, default=None
            Padding at the edges of each segment, passed to ``raw.filter``.
            ``None`` uses ``FILTER_PAD`` (``'edge'``: repeat the edge sample,
            like EEGLAB ``firfilt``). MNE's default (``'reflect_limited'``)
            inflates slow drifts at segment ends, which then get marked as
            artifacts.

        Returns
        -------
        None
            Filters are applied directly to ``raw``.
        """

        nyquist = raw.info['sfreq'] / 2.0
        if h_freq and h_freq >= nyquist:
            # e.g. the default 100 Hz low-pass after resampling to 200 Hz
            print(f"Warning: low-pass cutoff {h_freq} Hz is at or above the Nyquist "
                  f"frequency ({nyquist} Hz); low-pass filter skipped.")
            h_freq = None
        if h_freq:
            self.low_pass(raw, f_cutoff=h_freq, n_jobs=n_jobs, skip_by_annotation=skip_by_annotation,
                          pad=pad)
        if l_freq:
            self.high_pass(raw, f_cutoff=l_freq, n_jobs=n_jobs, skip_by_annotation=skip_by_annotation,
                           pad=pad)

    @staticmethod
    def high_pass(raw, f_cutoff=0.1, n_jobs=-1, skip_by_annotation=SEGMENT_SKIP, pad=None):
        """Apply a high-pass FIR filter to raw data in place.

        Parameters
        ----------
        raw : mne.io.BaseRaw
            Raw EEG object to filter.
        f_cutoff : float, default=0.1
            High-pass cutoff frequency in Hz.
        n_jobs : int, default=-1
            Number of jobs used by MNE.
        skip_by_annotation : tuple of str, default=('edge', 'bad_acq_skip')
            Annotations delimiting the segments filtered separately.
        pad : str | None, default=None
            Padding at segment edges; ``None`` uses ``FILTER_PAD`` (see ``Filter``).

        Returns
        -------
        None
            The operation mutates ``raw``.
        """

        raw.load_data().filter(l_freq=f_cutoff, h_freq=None, n_jobs=n_jobs,
                               skip_by_annotation=list(skip_by_annotation),
                               pad=FILTER_PAD if pad is None else pad)
        return

    @staticmethod
    def low_pass(raw, f_cutoff=40.0, n_jobs=-1, skip_by_annotation=SEGMENT_SKIP, pad=None):
        """Apply a low-pass FIR filter to raw data in place.

        Parameters
        ----------
        raw : mne.io.BaseRaw
            Raw EEG object to filter.
        f_cutoff : float, default=40.0
            Low-pass cutoff frequency in Hz.
        n_jobs : int, default=-1
            Number of jobs used by MNE.
        skip_by_annotation : tuple of str, default=('edge', 'bad_acq_skip')
            Annotations delimiting the segments filtered separately.
        pad : str | None, default=None
            Padding at segment edges; ``None`` uses ``FILTER_PAD`` (see ``Filter``).

        Returns
        -------
        None
            The operation mutates ``raw``.
        """

        raw.load_data().filter(l_freq=None, h_freq=f_cutoff, n_jobs=n_jobs,
                               skip_by_annotation=list(skip_by_annotation),
                               pad=FILTER_PAD if pad is None else pad)
        return


class ZapLine:
    def __init__(self, raw, fline=50, chunk_duration=30, n_jobs=-1):
        self.fline = fline
        self.chunk_duration = chunk_duration
        self.n_jobs = n_jobs
        self.report_stats = {"harmonics": []}
        # We don't auto-apply in __init__ anymore to give you control over the fig
        
    def apply(self, raw):
        """Executes cleaning and returns (raw, fig)"""
        print("\n" + "="*30)
        print("ZAPLINE SPATIAL FILTERING")
        print("="*30)

        if not raw.preload:
            raw.load_data()
            
        eeg_indices = mne.pick_types(raw.info, eeg=True)
        sfreq = raw.info['sfreq']
        data = raw.get_data(picks=eeg_indices).T
        
        # 1. Pre-processing Metrics for the Log
        n_fft = int(sfreq * 2)
        freqs, psd_before = signal.welch(data.T, sfreq, nperseg=n_fft)
        psd_before_avg = np.mean(psd_before, axis=0)

        max_h = int(np.floor((sfreq/2) / self.fline))
        freqs_to_clean = [self.fline * i for i in range(1, max_h + 1) if self.fline * i < (sfreq/2) - 2]
        
        print(f"Targeting fundamental {self.fline}Hz and {len(freqs_to_clean)-1} harmonics.")
        
        current_data = data.copy()
        chunk_size = int(self.chunk_duration * sfreq)
        # chunks never cross a boundary (apice.boundaries); segments shorter
        # than 1 s (and BAD_ACQ_SKIP spans) are left unchanged
        bounds, n_short = self._segment_chunk_bounds(get_segments(raw), chunk_size, int(sfreq))
        if n_short:
            print(f"ZapLine: {n_short} segment(s) shorter than 1 s left unchanged")

        # To store stats for the final text summary
        summary_stats = []

        # 2. Iterative Cleaning
        for f in freqs_to_clean:
            print(f" - Processing {f}Hz...", end="\r")
            
            # Run ZapLine core
            results = Parallel(n_jobs=self.n_jobs)(
                delayed(self._zapline_core)(current_data[s:e], sfreq, f) for s, e in bounds
            )
            for (s, e), res in zip(bounds, results):
                current_data[s:e] = res

            # Calculate SNR reduction for this harmonic
            _, psd_tmp = signal.welch(current_data.T, sfreq, nperseg=n_fft)
            psd_after_tmp = np.mean(psd_tmp, axis=0)
            
            snr_pre = self._calculate_snr(psd_before_avg, freqs, f)
            snr_post = self._calculate_snr(psd_after_tmp, freqs, f)
            summary_stats.append((f, snr_pre, snr_post))

        # 3. Final Text Report (printed to console/log file)
        print(f"\n\n{'Freq (Hz)':<10} | {'Pre-SNR':<10} | {'Post-SNR':<10} | {'Reduction':<10}")
        print("-" * 50)
        for f, pre, post in summary_stats:
            reduction = pre - post
            print(f"{f:<10} | {pre:<8.1f} dB | {post:<9.1f} dB | {reduction:<9.1f} dB")
            self.report_stats["harmonics"].append({
                "freq": f, "reduction": reduction
            })

        # Update the raw object in place
        raw._data[eeg_indices, :] = current_data.T
        
        # Generate the figure for the HTML/PDF report
        psd_final_avg = np.mean(psd_tmp, axis=0)
        fig = self._generate_diagnostic_fig(freqs, psd_before_avg, psd_final_avg)
        
        return raw, fig

    def _generate_diagnostic_fig(self, freqs, pre, post):
        """Creates and returns the matplotlib figure for the report."""
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.semilogy(freqs, pre, label='Pre-ZapLine', color='red', alpha=0.5)
        ax.semilogy(freqs, post, label='Post-ZapLine', color='black', linewidth=1)
        ax.set_xlim(0, min(450, freqs[-1]))
        ax.set_title(f"ZapLine Spectral Impact ({self.fline}Hz + Harmonics)")
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Power (dB)")
        ax.legend()
        ax.grid(True, alpha=0.2)
        plt.tight_layout()
        return fig

    @staticmethod
    def _chunk_bounds(n_samples, chunk_size):
        """(start, stop) of the chunks; a last chunk shorter than half a chunk is
        merged into the previous one (a few samples are too short to filter)."""
        if chunk_size <= 0 or n_samples <= chunk_size:
            return [(0, n_samples)]
        starts = list(range(0, n_samples, chunk_size))
        if n_samples - starts[-1] < chunk_size / 2:
            starts.pop()
        return list(zip(starts, starts[1:] + [n_samples]))

    @staticmethod
    def _segment_chunk_bounds(segments, chunk_size, min_samples):
        """Chunks (``_chunk_bounds``) laid out within each segment; segments
        shorter than ``min_samples`` get none. Returns (bounds, n_short)."""
        bounds, n_short = [], 0
        for s, e in segments:
            if e - s < min_samples:
                n_short += 1
                continue
            bounds += [(s + a, s + b) for a, b in ZapLine._chunk_bounds(e - s, chunk_size)]
        return bounds, n_short

    @staticmethod
    def _zapline_core(x, sfreq, fline):
        n_samples, n_chans = x.shape
        T_samples = int(np.round(sfreq / fline))
        kernel = np.ones(T_samples) / T_samples
        x_prime = signal.convolve(x, kernel[:, np.newaxis], mode='same')
        x_res = x - x_prime
        b, a = signal.butter(4, [fline-1, fline+1], btype='bandpass', fs=sfreq)
        x_biased = signal.filtfilt(b, a, x_res, axis=0)
        c0 = np.dot(x_res.T, x_res) + np.eye(n_chans) * (np.trace(np.dot(x_res.T, x_res)) * 1e-6 / n_chans)
        c1 = np.dot(x_biased.T, x_biased)
        evals, M = linalg.eigh(c1, c0)
        idx = np.argsort(evals)[::-1]
        evals, M = evals[idx], M[:, idx]
        
        # Use the Z-score logic from before
        n_rem = ZapLine._find_n_remove(evals)
        
        M_inv = linalg.pinv(M)
        D = np.dot(M[:, n_rem:], M_inv[n_rem:, :])
        return x_prime + np.dot(x_res, D)
    
    @staticmethod
    def _calculate_snr(psd, freqs, f):
        idx_f = (freqs >= f - 0.5) & (freqs <= f + 0.5)
        idx_n = (freqs >= f - 2.5) & (freqs <= f + 2.5) & ~idx_f
        return 10 * np.log10(np.mean(psd[idx_f]) / np.mean(psd[idx_n]))

    @staticmethod
    def _find_n_remove(evals):
        """Determines how many spatial components represent line noise."""
        ratios = evals[:-1] / np.maximum(evals[1:], 1e-12)
        med = np.median(ratios[int(len(ratios)*0.3):])
        mad = np.median(np.abs(ratios - med)) + 1e-6
        thresh = med + (3.0 * (mad / 0.6745))
        
        candidates = np.where(ratios[:int(len(evals)*0.15)] > thresh)[0]
        return candidates[-1] + 1 if len(candidates) > 0 else 0
