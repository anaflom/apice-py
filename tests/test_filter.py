"""ZapLine line-noise filter (apice.filter.ZapLine)."""

import contextlib
import io

import mne
import numpy as np
from scipy import signal

from apice.filter import ZapLine


def _psd_at(data, sfreq, f):
    freqs, psd = signal.welch(data, sfreq, nperseg=int(2 * sfreq))
    return psd[:, np.argmin(np.abs(freqs - f))].mean()


def test_chunk_bounds_merge_short_last_chunk():
    assert ZapLine._chunk_bounds(90001, 15000)[-1] == (75000, 90001)    # 1 sample merged
    assert ZapLine._chunk_bounds(90000, 15000)[-1] == (75000, 90000)
    assert ZapLine._chunk_bounds(100000, 15000)[-1] == (90000, 100000)  # 10000 >= half: own chunk
    assert ZapLine._chunk_bounds(1000, 15000) == [(0, 1000)]


def test_zapline_recording_with_one_extra_sample():
    """Bug: a recording of k x 30 s + 1 sample left a 1-sample chunk, which crashed the
    band-pass inside ZapLine (run_preprocessing with the default line_noise_freq_initial=50)."""
    sfreq, n_ch = 500.0, 16
    n = int(60 * sfreq) + 1
    rng = np.random.default_rng(0)
    t = np.arange(n) / sfreq
    data = rng.standard_normal((n_ch, n)) * 10e-6
    data += np.outer(rng.uniform(0.5, 1.5, n_ch), np.sin(2 * np.pi * 50 * t)) * 20e-6
    raw = mne.io.RawArray(data, mne.create_info(n_ch, sfreq, "eeg"), verbose="ERROR")
    before = _psd_at(raw.get_data(), sfreq, 50)
    with contextlib.redirect_stdout(io.StringIO()):
        raw, _ = ZapLine(raw, fline=50, n_jobs=1).apply(raw)
    assert raw.n_times == n
    assert _psd_at(raw.get_data(), sfreq, 50) < before / 10
