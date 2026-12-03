"""Artifact detection algorithms for EEG preprocessing.

This module provides a comprehensive set of artifact detection algorithms
for identifying and marking bad data in continuous and epoched EEG recordings.
Algorithms include amplitude-based detection, frequency-domain analysis, and
cross-electrode correlation methods. Each detection method is configurable via
parameter dictionaries passed to ``ArtifactsConfiguration`` and executed within
the main artifact rejection pipeline.
"""

import numbers
import numpy as np
from mne.time_frequency import psd_array_multitaper
from scipy import interpolate
from scipy.stats import yeojohnson
import warnings


from apice import reference as _ref
from apice.thresholds import detector_key, resolve as _resolve_thresholds
from apice.utils import  (get_data_size,
                         mask_bad_segments,
                         include_short_bad_segments,
                         reject_short_good_segments,
)


def _breaks(raw):
    """Recording boundaries of the artifacts attached to ``raw`` (sample
    indices where a new segment starts; None for epochs). See
    ``apice.boundaries``."""
    return getattr(getattr(raw, "artifacts", None), "breaks", None)


class _ArtifactsView:
    """The masks of an ``ArtifactsRaw`` restricted to samples ``[s, e)``
    (read-only views, for features computed on one segment)."""

    def __init__(self, art, s, e):
        self.BCT = art.BCT[..., s:e]
        self.BT = art.BT[..., s:e]
        self.BC = art.BC
        self.n_channels = art.n_channels
        self.n_samples = e - s
        self.n_epochs = 1
        self.ch_names = getattr(art, "ch_names", None)


class _SegmentView:
    """A continuous Raw restricted to samples ``[s, e)``: what the feature
    functions of the detectors read (``_data``, ``info``, ``times``,
    ``get_data``, ``artifacts``), without copying the data."""
    preload = True

    def __init__(self, raw, s, e):
        self._data = raw._data[..., s:e]
        self.info = raw.info
        self.ch_names = raw.ch_names
        self.times = raw.times[s:e]
        art = getattr(raw, "artifacts", None)
        if art is not None:
            self.artifacts = _ArtifactsView(art, s, e)

    def get_data(self):
        return self._data

    def get_data_size(self):
        return self._data.shape[0], self._data.shape[1], 1


def _per_segment(raw, func, *args, window=None):
    """Compute a detector feature ``func(raw, *args)`` separately on each
    segment between recording boundaries (``apice.boundaries``) and stitch
    the results along time, so that no window, running average or difference
    crosses a boundary. Thresholds are then computed on the whole recording.

    A window longer than a segment is shortened to the segment (the feature
    functions use a single window then). Segments shorter than
    ``MIN_WINDOW_FRACTION`` of ``window`` (seconds) are not computed: NaN,
    which is never marked and is left out of the relative thresholds.
    Epochs, or Raw without boundaries: ``func(raw, *args)``.
    """
    from apice.boundaries import MIN_WINDOW_FRACTION
    breaks = _breaks(raw)
    if breaks is None or not len(breaks) or np.ndim(raw._data) != 2:
        return func(raw, *args)
    n_ch, n = raw._data.shape
    edges = [0, *sorted(int(b) for b in breaks if 0 < b < n), n]
    sf = raw.info["sfreq"]
    outs, skipped = None, 0
    for s, e in zip(edges[:-1], edges[1:]):
        if window and (e - s) / sf < MIN_WINDOW_FRACTION * window:
            skipped += 1
            continue
        res = func(_SegmentView(raw, s, e), *args)
        single = not isinstance(res, tuple)
        res = (res,) if single else res
        if outs is None:
            outs = [np.full(r.shape[:-1] + (n,), np.nan) for r in res]
        for o, r in zip(outs, res):
            o[..., s:e] = r
    if skipped:
        print(f"-- {skipped} segment(s) shorter than {MIN_WINDOW_FRACTION:g} x the {window} s "
              "window: not computed (no marks)")
    if outs is None:   # every segment too short
        res = func(raw, *args)
        single = not isinstance(res, tuple)
        outs = [np.full(np.shape(r), np.nan) for r in ((res,) if single else res)]
    return outs[0] if single else tuple(outs)


def _is_number(x):
    """True for a real scalar (Python or numpy int/float), False for bools and sequences."""
    return isinstance(x, numbers.Real) and not isinstance(x, (bool, np.bool_))


# %% CLASSES FOR ARTIFACTS DETECTION

class DetectionMethod:
    """Base class for artifact detection algorithms.

    Provides common interface, preprocessing/postprocessing steps, and
    parameter management for all detection algorithm subclasses.

    Parameters
    ----------
    bad_data : str | None, default=None
        Artifact mask to use for exclusion ('bct', 'bc', 'bt', or None).
    do_reference_data : bool, default=False
        Apply average reference before detection computation.
    do_zscore : bool, default=False
        Apply z-score standardization before detection.
    mask : float | int, default=0
        Time window (seconds) to mask around detected artifacts.
    update_artifacts : bool, default=True
        If True, update ``raw.artifacts.BCT`` with detected samples.
    remove_bct : bool, default=True
        Include bad-channel-time mask in exclusion.
    remove_bt : bool, default=True
        Include bad-time mask in exclusion.
    remove_bc : bool, default=True
        Include bad-channel mask in exclusion.
    name : str | None, default=None
        Algorithm name for logging and configuration.
    group_name : str | None, default=None
        Configuration group this algorithm belongs to.
    verbose : bool, default=True
        Print algorithm progress and rejection statistics.
    """

    def __init__(self, bad_data=None, do_reference_data=False, do_zscore=False, 
                 mask=0, update_artifacts=True,
                 remove_bct=True, remove_bt=True, remove_bc=True,
                 name=None, group_name=None, verbose=True):

        # Arreange parameters
        self.params_compute = dict(bad_data=bad_data, do_reference_data=do_reference_data, do_zscore=do_zscore)
        self.params_reject = dict(mask=mask, update_artifacts=update_artifacts, remove_bct=remove_bct, remove_bt=remove_bt, remove_bc=remove_bc)
        
        self.name = name
        self.group_name = group_name
        self.verbose = verbose
        
    def _steps_pre_compute(self, raw):
        """Apply preprocessing transformations before detection computation.

        Parameters
        ----------
        raw : mne.io.Raw | mne.Epochs
            Input raw object.

        Returns
        -------
        raw : mne.io.Raw | mne.Epochs
            Preprocessed raw object (may be referenced/normalized).
        """
        # print info
        if self.verbose:
            print(f'Computing signal {self.name}...')
            for k in self.params_compute.keys():
                print(f'-- {k}: {self.params_compute[k]}')

        # Apply average reference or Z-score if requiered
        if self.params_compute['do_reference_data']:
            raw, self.ref = _set_reference(raw, bad_data=self.params_compute['bad_data'])
        if self.params_compute['do_zscore']:
            raw, self.sd = _compute_z_score(raw, bad_data=self.params_compute['bad_data'])
        
        return raw
    
    def _steps_post_compute(self, raw):
        """Restore original data scale after detection computation.

        Parameters
        ----------
        raw : mne.io.Raw | mne.Epochs
            Raw object with transformed data.

        Returns
        -------
        raw : mne.io.Raw | mne.Epochs
            Raw object with original scale restored.
        """
        # save some info
        self.sfreq = raw.info['sfreq']
        self.data_shape = np.shape(raw._data)
        
        # Get data back
        if self.params_compute['do_zscore']:
            raw = _return_data_after_zscore(raw, self.sd)
        if self.params_compute['do_reference_data']:
            raw = _return_data_after_referencing(raw, self.ref)
        
        return raw
        
    def _steps_pre_reject(self):
        """Log rejection parameters and begin rejection phase."""
        if self.verbose:
            print('Rejecting data based on the signal {}...'.format(self.name))
            for k in self.params_reject.keys():
                print('-- {}: '.format(k), self.params_reject[k])
                
    def _steps_post_reject(self, raw, bct, show_rej=None):
        """Apply masking, update artifact matrix, and log rejection statistics.

        Parameters
        ----------
        raw : mne.io.Raw | mne.Epochs
            Raw object with current artifact matrix.
        bct : numpy.ndarray
            Bad-channel-time binary mask from detection.
        show_rej : dict | None, default=None
            Additional rejection statistics to display.

        Returns
        -------
        bct : numpy.ndarray
            Masked bad-channel-time array.
        raw : mne.io.Raw | mne.Epochs
            Updated raw object with modified artifact matrix.
        """
        # Mask around artifacts
        if self.params_reject['mask']:
            mask_length = np.round(self.params_reject['mask'] * raw.info['sfreq'])
            if len(np.shape(bct)) == 2:
                bct, _ = mask_bad_segments(bct, mask_length, axis=1, breaks=_breaks(raw))
            else:
                bct, _ = mask_bad_segments(bct, mask_length, axis=2)

        # the active (flat) reference channels are never marked (apice.reference)
        bct = _ref.mask_bct(raw.artifacts, bct)

        # keep some info
        n = np.size(bct)
        self.rej_new = np.sum(np.logical_and(raw.artifacts.BCT==0, bct) )/ n
        self.rej = np.sum(bct) / n 
        
        # Update rejection matrix
        if self.params_reject['update_artifacts']:
            raw.artifacts.BCT[bct] = 1 

        # Display the rejected data
        if self.verbose:
            print('-- Rejected data: ', np.round(self.rej * 100, 2), '%')
            if show_rej:
                for k,v in show_rej.items():
                        print('   - {} '.format(k), np.round(v / n * 100, 2), '%')
            print('-- Newly rejected data: ', np.round(self.rej_new * 100, 2), '%')
        
        return bct, raw
    

class Amplitude(DetectionMethod):
    """Detect artifacts via absolute amplitude thresholding.

    Identifies samples exceeding specified amplitude limits, with optional
    transformation (log, square root, power) and per-channel relative thresholding.

    Parameters
    ----------
    data_transformation : str, default='none'
        Transform to apply ('none', 'log', 'sqrt', 'power', 'yeojohnson').
    threshold : float, default=100
        Amplitude threshold in microvolts or transformed units.
    iq_half : bool, default=False
        If True, use IQR/2 for relative rejection instead of IQR.
    yeojohnson_lambda : float | None, default=None
        Lambda parameter for Yeo-Johnson transformation.
    rejection : str, default='relative'
        Type of rejection ('absolute', 'relative').

    See Also
    --------
    DetectionMethod : Base detection class.
    """
    
    def __init__(self, bad_data=None, do_reference_data=False, do_zscore=False, name=None, group_name=None, verbose=True, 
                 thresh_type='outliers_per_channel', thresh=2, mask=0, update_artifacts=True,
                 remove_bct=True, remove_bt=True, remove_bc=True):
        
        super().__init__(bad_data=bad_data, 
                         do_reference_data=do_reference_data, 
                         do_zscore=do_zscore, 
                         mask=mask,
                         update_artifacts=update_artifacts,
                         remove_bct=remove_bct,
                         remove_bt=remove_bt,
                         remove_bc=remove_bc,
                         name=name,
                         group_name=group_name,
                         verbose=verbose)
        
        # Arreange parameters for rejection
        self.params_reject['thresh_type'] = thresh_type
        self.params_reject['thresh'] = thresh
                
    
    def compute(self, raw):
        
        # steps before computation
        raw = self._steps_pre_compute(raw)
        
        # Compute
        self._data = _per_segment(raw, self.amplitude)
        
        # steps after computation
        raw = self._steps_post_compute(raw)
        

    def reject(self, raw):
        
        # steps before rejection
        self._steps_pre_reject()
        
        # Reject data 
        if self.params_reject['thresh_type']=='absolute':
            transform=None
        else:
            transform=None
        if isinstance(self.params_reject['thresh'], list) and len(self.params_reject['thresh'])==2:
            iq_half=False
        else:
            iq_half=True
        bct, rl_sum, ru_sum = reject_data(self._data.copy(), raw, self.params_reject['thresh'], 
                                          key=detector_key(self),
                                          rejection=self.params_reject['thresh_type'], 
                                          transform=transform,
                                          remove_bct=self.params_reject['remove_bct'],
                                          remove_bt=self.params_reject['remove_bt'],
                                          remove_bc=self.params_reject['remove_bc'],
                                          iq_half=iq_half)
        
        # steps after rejection
        bct, raw = self._steps_post_reject(raw, bct, show_rej={'threshold':rl_sum+ru_sum})
        
        return raw, bct

    @staticmethod
    def amplitude(raw): 
        amp = raw.get_data()
        return amp
    


class RunningAverage(DetectionMethod):
    """Detect artifacts via running average of amplitude.

    Computes sliding window average of signal magnitude and flags samples
    exceeding threshold relative to local statistics.

    Parameters
    ----------
    window_size : int
        Window size in samples for running average.
    threshold : float
        Amplitude threshold for detection.
    iq_half : bool, default=False
        Use IQR/2 for relative thresholding.

    See Also
    --------
    DetectionMethod : Base detection class.
    """

    def __init__(self, bad_data=None, fast_wind=0.05, slow_wind=0.15, do_reference_data=False, do_zscore=False, name=None, group_name=None, verbose=True, 
                 thresh_type='outliers_per_channel', thresh_fast=2.0, thresh_diff=3.0, mask=0, update_artifacts=True,
                 remove_bct=True, remove_bt=True, remove_bc=True):
        
        super().__init__(bad_data=bad_data, 
                         do_reference_data=do_reference_data, 
                         do_zscore=do_zscore, 
                         mask=mask,
                         update_artifacts=update_artifacts,
                         remove_bct=remove_bct,
                         remove_bt=remove_bt,
                         remove_bc=remove_bc,
                         name=name,
                         group_name=group_name,
                         verbose=verbose)
        
        # Arreange parameters for computation
        self.params_compute['fast_wind'] = fast_wind
        self.params_compute['slow_wind'] = slow_wind
        
        # Arreange parameters for rejection
        self.params_reject['thresh_type'] = thresh_type
        self.params_reject['thresh_fast'] = thresh_fast
        self.params_reject['thresh_diff'] = thresh_diff
                 
    
    def compute(self, raw):
        
        # steps before computation
        raw = self._steps_pre_compute(raw)
        
        # Compute
        self._data_fast, self._data_diff = _per_segment(raw, self.runningaverage, self.params_compute['fast_wind'],
                                                        self.params_compute['slow_wind'],
                                                        window=self.params_compute['slow_wind'])
        
        # steps after computation
        raw = self._steps_post_compute(raw)
        
     
    def reject(self, raw):
        
        # steps before rejection
        self._steps_pre_reject()
        
        # Reject data 
        if self.params_reject['thresh_type']=='absolute':
            transform=None
        else:
            transform=None

        if isinstance(self.params_reject['thresh_fast'], list) and len(self.params_reject['thresh_fast'])==2:
            iq_half=False
        else:
            iq_half=True
        bct_fast, rl_sum_fast, ru_sum_fast = reject_data(self._data_fast.copy(), raw, self.params_reject['thresh_fast'], 
                                                         key=detector_key(self, 'fast'),
                                                         rejection=self.params_reject['thresh_type'], 
                                                         transform=transform,
                                                         remove_bct=self.params_reject['remove_bct'],
                                                         remove_bt=self.params_reject['remove_bt'],
                                                         remove_bc=self.params_reject['remove_bc'],
                                                         iq_half=iq_half)
        if isinstance(self.params_reject['thresh_diff'], list) and len(self.params_reject['thresh_diff'])==2:
            iq_half=False
        else:
            iq_half=True
        bct_diff, rl_sum_diff, ru_sum_diff = reject_data(self._data_diff.copy(), raw, self.params_reject['thresh_diff'], 
                                                         key=detector_key(self, 'diff'),
                                                         rejection=self.params_reject['thresh_type'], 
                                                         transform=transform,
                                                         remove_bct=self.params_reject['remove_bct'],
                                                         remove_bt=self.params_reject['remove_bt'],
                                                         remove_bc=self.params_reject['remove_bc'],
                                                         iq_half=iq_half)
        bct = np.logical_or(bct_fast, bct_diff)

        # steps after rejection
        show_rej={'fast threshold':rl_sum_fast+ru_sum_fast,
                  'diff threshold':rl_sum_diff+ru_sum_diff}
        bct, raw = self._steps_post_reject(raw, bct, show_rej=show_rej)
    
        return raw, bct
            


    @staticmethod
    def runningaverage(raw, fast_wind, slow_wind):
        
        # get data 
        n_channels, n_samples, n_epochs = get_data_size(raw)
        eeg_data = raw._data.copy()  
        if len(np.shape(raw._data))==2:
            eeg_data = np.reshape(eeg_data, (n_epochs, n_channels, n_samples))
    
        # intialize varaibles
        fast_average = np.empty((n_epochs, n_channels, n_samples))
        fast_average[:] = np.nan
        slow_average = np.empty((n_epochs, n_channels, n_samples))
        slow_average[:] = np.nan
    
        # Compute the running average
        n_fast = int(raw.info['sfreq']*fast_wind)
        n_slow = int(raw.info['sfreq']*slow_wind)
        for iep in range(n_epochs):
            for ich in range(n_channels):
                fast_average[iep, ich, :] = running_mean(eeg_data[iep,ich,:], n_fast)
                slow_average[iep, ich, :] = running_mean(eeg_data[iep,ich,:], n_slow)
        diff_average = fast_average - slow_average    
            
        # reshape if necessary
        if len(np.shape(raw._data))==2:
            fast_average = np.squeeze(np.transpose(fast_average,(1,2,0)), axis=2)
            slow_average = np.squeeze(np.transpose(slow_average,(1,2,0)), axis=2)
            diff_average = np.squeeze(np.transpose(diff_average,(1,2,0)), axis=2)  
                
        return fast_average, diff_average

def running_mean(x, N):
    """Compute running average of array with edge padding.

    Parameters
    ----------
    x : numpy.ndarray
        Input array.
    N : int
        Window size in samples.

    Returns
    -------
    numpy.ndarray
        Running average with same shape as input (edge-padded).
    """
    # a window shorter than one sample (wind * sfreq < 1) is the data itself;
    # N = 0 used to fail (cumsum[:-0] is empty)
    N = int(N)
    if N <= 1:
        return np.asarray(x, dtype=float).copy()
    if N % 2 ==0:
        x_ini = np.full(int(N/2), x[0])
        x_end = np.full(int(N/2), x[-1])
    else:
        x_ini = np.full(int(N/2)+1, x[0])
        x_end = np.full(int(N/2), x[-1])
    x = np.concatenate((x_ini, x, x_end),axis=0)
    cumsum = np.cumsum(x) 
    return (cumsum[N:] - cumsum[:-N]) / float(N)

class TimeVariance(DetectionMethod):
    """Detect artifacts via time-domain variance analysis.

    Identifies time windows with anomalously high variance using quantile-based
    thresholding on rolling window variance.

    Parameters
    ----------
    window_size : int
        Variance window size in samples.
    threshold : float
        Variance deviation threshold.
    iq_half : bool, default=False
        Use IQR/2 for relative thresholding.

    See Also
    --------
    DetectionMethod : Base detection class.
    """
    
    def __init__(self, bad_data=None, do_reference_data=False, do_zscore=False, name=None, group_name=None, verbose=True, 
                 time_window=0.5, time_window_step=0.1, 
                 thresh_type='outliers_per_channel', thresh=[None, 2.5], mask=0, update_artifacts=True,
                 remove_bct=True, remove_bt=True, remove_bc=True):
        
        super().__init__(bad_data=bad_data, 
                         do_reference_data=do_reference_data, 
                         do_zscore=do_zscore, 
                         mask=mask,
                         update_artifacts=update_artifacts,
                         remove_bct=remove_bct,
                         remove_bt=remove_bt,
                         remove_bc=remove_bc,
                         name=name,
                         group_name=group_name,
                         verbose=verbose)
        
        # Arreange parameters for computation
        self.params_compute['time_window'] = time_window
        self.params_compute['time_window_step'] = time_window_step
        
        # Arreange parameters for rejection
        self.params_reject['thresh_type'] = thresh_type
        self.params_reject['thresh'] = thresh
               
    
    def compute(self, raw):
        
        # steps before computation
        raw = self._steps_pre_compute(raw)
        
        # Compute
        self._data = _per_segment(raw, self.timevariance, self.params_compute['time_window'],
                                  self.params_compute['time_window_step'], window=self.params_compute['time_window'])
        
        # steps after computation
        raw = self._steps_post_compute(raw)
        

    def reject(self, raw):
        
        # steps before rejection
        self._steps_pre_reject()
        
        # Reject data 
        if self.params_reject['thresh_type']=='absolute':
            transform=None
        else:
            transform='sqrt'
        bct, rl_sum, ru_sum = reject_data(self._data.copy(), raw, self.params_reject['thresh'], 
                                          key=detector_key(self),
                                          transform=transform, 
                                          rejection=self.params_reject['thresh_type'],
                                          remove_bct=self.params_reject['remove_bct'],
                                          remove_bt=self.params_reject['remove_bt'],
                                          remove_bc=self.params_reject['remove_bc'],
                                          )
            
          
        # steps after rejection
        show_rej={'lower threshold':rl_sum,
                  'upper threshold':ru_sum}
        bct, raw = self._steps_post_reject(raw, bct, show_rej=show_rej)
    
        return raw, bct
    
    @staticmethod
    def timevariance(raw, time_window, time_window_step):
        
        n_channels, n_samples, n_epochs = get_data_size(raw)
        
        # find the time windows
        if time_window and time_window<(n_samples/raw.info['sfreq']):
            i_t, time_tw = define_time_window(raw, time_window,time_window_step)
            n_tw = np.shape(i_t)[1]
        else:
            i_t = np.arange(0,n_samples)
            n_tw = 1
        
        # get the data
        eeg_data = raw._data.copy()  
        if len(np.shape(raw._data))==2:
            eeg_data = np.reshape(eeg_data, (n_epochs, n_channels, n_samples))
    
        # compute time variance in time windows
        std_tw = np.empty((n_epochs, n_channels, n_tw))
        std_tw[:] = np.nan
        for ep in np.arange(n_epochs):
            for el in np.arange(n_channels):
                data = eeg_data[ep, el, :]
                data_time_window = data[i_t]
                std_tw[ep, el, :] = np.std(data_time_window, axis=0)
        
        # interpolate to have it in the data size
        if time_window and time_window<(n_samples/raw.info['sfreq']):
            std = interpolate_tw(raw, std_tw, time_tw)
        else:
            std = np.tile(std_tw, (1,1,n_samples))
        
        # reshape
        if len(np.shape(raw._data))==2:
            std = np.squeeze(np.transpose(std,(1,2,0)), axis=2)
                      
        return std
    
    
    
class MaxChange(DetectionMethod):
    """Detect artifacts via maximum sample-to-sample amplitude change.

    Identifies samples where the maximum difference between consecutive samples
    exceeds threshold in a time window.

    Parameters
    ----------
    time_window : float
        Window duration in seconds for change computation.
    time_window_step : float
        Step size in seconds for sliding window.
    threshold : float
        Maximum change threshold in microvolts.
    iq_half : bool, default=False
        Use IQR/2 for relative thresholding.

    See Also
    --------
    DetectionMethod : Base detection class.
    """
    
    def __init__(self, bad_data=None, do_reference_data=False, do_zscore=False, name=None, group_name=None, verbose=True, 
                 time_window=0.100, time_window_step=0.01, 
                 thresh_type='outliers_per_channel', thresh=[None, 2.0], mask=0, update_artifacts=True,
                 remove_bct=True, remove_bt=True, remove_bc=True):
        
        super().__init__(bad_data=bad_data, 
                         do_reference_data=do_reference_data, 
                         do_zscore=do_zscore, 
                         mask=mask,
                         update_artifacts=update_artifacts,
                         remove_bct=remove_bct,
                         remove_bt=remove_bt,
                         remove_bc=remove_bc,
                         name=name,
                         group_name=group_name,
                         verbose=verbose)
        
        # Arreange parameters for computation
        self.params_compute['time_window'] = time_window
        self.params_compute['time_window_step'] = time_window_step
        
        # Arreange parameters for rejection
        self.params_reject['thresh_type'] = thresh_type
        self.params_reject['thresh'] = thresh
                 
    
    def compute(self, raw):
        
        # steps before computation
        raw = self._steps_pre_compute(raw)
        
        # Compute
        self._data = _per_segment(raw, maxchange, self.params_compute['time_window'],
                                  self.params_compute['time_window_step'], window=self.params_compute['time_window'])
        
        # steps after computation
        raw = self._steps_post_compute(raw)
        

    def reject(self, raw):
        
        # steps before rejection
        self._steps_pre_reject()
        
        # Reject data 
        if self.params_reject['thresh_type']=='absolute':
            transform=None
        else:
            transform='cbrt'
        bct, rl_sum, ru_sum = reject_data(self._data.copy(), raw, self.params_reject['thresh'], 
                                          key=detector_key(self),
                                          transform=transform, 
                                          rejection=self.params_reject['thresh_type'],
                                          remove_bct=self.params_reject['remove_bct'],
                                          remove_bt=self.params_reject['remove_bt'],
                                          remove_bc=self.params_reject['remove_bc'],
                                          )
         
        # steps after rejection
        show_rej={'lower threshold':rl_sum,
                  'upper threshold':ru_sum}
        bct, raw = self._steps_post_reject(raw, bct, show_rej=show_rej)
        
        return raw, bct
    

class CrossElectrodesOutlier(DetectionMethod):
    """Detect multi-channel artifacts via cross-electrode correlation anomalies.

    Identifies samples where one or more channels show atypical correlation
    patterns with neighboring electrodes, indicating focal artifacts.

    Parameters
    ----------
    threshold : float
        Correlation deviation threshold.
    method : str, default='zscore'
        Statistical method for outlierness ('zscore', 'iqr').
    iq_half : bool, default=False
        Use IQR/2 for relative thresholding.

    See Also
    --------
    DetectionMethod : Base detection class.
    """
    
    def __init__(self, bad_data=None, do_reference_data=False, do_zscore=True, name=None, group_name=None, verbose=True, 
                 time_window=0.020, time_window_step=0.005, 
                 thresh=2.5, mask=0, update_artifacts=True,
                 remove_bct=True, remove_bt=True, remove_bc=True):
        
        # data cannot be referenced to the average before computation
        if do_reference_data:
            do_reference_data = False
            warnings.warn('No reference average before computation allowed, set to False')
            
        # data must z-scored before computation
        if not do_zscore:
            do_zscore = True
            warnings.warn('z-score before computation is mandatory, set to True')
            
        super().__init__(bad_data=bad_data, 
                         do_reference_data=do_reference_data, 
                         do_zscore=do_zscore, 
                         mask=mask,
                         update_artifacts=update_artifacts,
                         remove_bct=remove_bct,
                         remove_bt=remove_bt,
                         remove_bc=remove_bc,
                         name=name,
                         group_name=group_name,
                         verbose=verbose)
        
        # Arreange parameters for computation
        self.params_compute['time_window'] = time_window
        self.params_compute['time_window_step'] = time_window_step
        
        # Arreange parameters for rejection
        self.params_reject['thresh'] = thresh
                 
    
    def compute(self, raw):
        
        # steps before computation
        raw = self._steps_pre_compute(raw)
        
        # Compute
        self._data = _per_segment(raw, self.acrosselectrodesoutlier, self.params_compute['time_window'],
                                  self.params_compute['time_window_step'], window=self.params_compute['time_window'])
        
        # steps after computation
        raw = self._steps_post_compute(raw)
        
        
    def reject(self, raw):
        
        # steps before rejection
        self._steps_pre_reject()
        
        
        # Reject data. The measure is one-sided (large deviation = outlier),
        # so a single number is used as the upper threshold only.
        thresh = self.params_reject['thresh']
        if _is_number(thresh):
            thresh = [None, thresh]
        bct, rl_sum, ru_sum = reject_data(self._data.copy(), raw, thresh, rejection='absolute')
        
        # steps after rejection
        bct, raw = self._steps_post_reject(raw, bct, show_rej={'threshold': ru_sum})
        
        return raw, bct
    
    @staticmethod
    def acrosselectrodesoutlier(raw, time_window, time_window_step):
        
        n_channels, n_samples, n_epochs = get_data_size(raw)
        
        # find the time windows
        if time_window and time_window<(n_samples/raw.info['sfreq']):
            i_t, time_tw = define_time_window(raw, time_window,time_window_step)
            n_tw = np.shape(i_t)[1]
        else:
            i_t = np.arange(0,n_samples)[:, np.newaxis]  # one window, 2-D like define_time_window
            n_tw = 1

        # get the data
        eeg_data = raw._data.copy()
        bct = raw.artifacts.BCT.copy()
        if len(np.shape(raw._data))==2:
            eeg_data = np.reshape(eeg_data, (n_epochs, n_channels, n_samples))
            bct = np.reshape(bct, (n_epochs, n_channels, n_samples))
        
        # clean data
        eeg_data_clean = eeg_data.copy()
        eeg_data_clean[bct==1] = np.nan
        
        # comput electrodes activity relatively to the variance across electrodes in time windows
        el_desviation_tw = np.empty((n_epochs, n_channels, n_tw))
        el_desviation_tw[:] = 0
        for ep in np.arange(n_epochs):
            for itw in range(np.shape(i_t)[1]):
                d = eeg_data_clean[ep, :, i_t[:,itw]].flatten()
                idx = np.isnan(d)==0
                if np.sum(idx)>10:
                    q3 = np.percentile(abs(d[np.isnan(d)==0]), 50)
                    IQ = 2*q3
                    dd = eeg_data[ep, :, i_t[:,itw]]
                    mu = np.mean(dd, axis=0)
                    el_desviation_tw[ep,:,itw] = (abs(mu)-q3) / IQ
                    
        # interpolate to have it in the data size
        if time_window and time_window<(n_samples/raw.info['sfreq']):
            el_desviation = interpolate_tw(raw, el_desviation_tw, time_tw)
        else:
            el_desviation = np.tile(el_desviation_tw, (1,1,n_samples))
                     
        # reshape
        if len(np.shape(raw._data))==2:
            el_desviation = np.squeeze(np.transpose(el_desviation,(1,2,0)), axis=2)
                         
        return el_desviation
    
      

class Power(DetectionMethod):
    """Detect artifacts via frequency-domain power analysis.

    Computes power spectrum in specified frequency bands and flags samples
    with anomalous power levels (e.g., excessive 50/60 Hz line noise or
    broadband high-frequency content).

    Parameters
    ----------
    l_freq : float
        Low frequency bound in Hz.
    h_freq : float
        High frequency bound in Hz.
    threshold : float
        Power threshold for detection.
    iq_half : bool, default=False
        Use IQR/2 for relative thresholding.

    See Also
    --------
    DetectionMethod : Base detection class.
    """
    
    def __init__(self, bad_data=None, do_reference_data=False, do_zscore=False, name=None, group_name=None, verbose=True, 
                 time_window=10, time_window_step=5, freq_band=[20, 40],
                 thresh=[None,2.0], mask=0.05, update_artifacts=True,
                 remove_bct=True, remove_bt=True, remove_bc=True):
        
        super().__init__(bad_data=bad_data, 
                         do_reference_data=do_reference_data, 
                         do_zscore=do_zscore, 
                         mask=mask,
                         update_artifacts=update_artifacts,
                         remove_bct=remove_bct,
                         remove_bt=remove_bt,
                         remove_bc=remove_bc,
                         name=name,
                         group_name=group_name,
                         verbose=verbose)
        
        # Arreange parameters for computation
        self.params_compute['time_window'] = time_window
        self.params_compute['time_window_step'] = time_window_step
        self.params_compute['freq_band'] = freq_band
        
        # Arreange parameters for rejection
        self.params_reject['thresh'] = thresh
                 
    
    def compute(self, raw):
        
        # steps before computation
        raw = self._steps_pre_compute(raw)
        
        # Compute
        self._data = _per_segment(raw, self.powerperband, self.params_compute['time_window'],
                                  self.params_compute['time_window_step'], self.params_compute['freq_band'],
                                  window=self.params_compute['time_window'])
        
        # steps after computation
        raw = self._steps_post_compute(raw)
        

    def reject(self, raw):
        
        # steps before rejection
        self._steps_pre_reject()
        
        # Reject data 
        transform=None
        bct, rl_sum, ru_sum = reject_data(self._data.copy(), raw, self.params_reject['thresh'], 
                                          key=detector_key(self),
                                          rejection='outliers_all',
                                          transform=transform,
                                          remove_bct=self.params_reject['remove_bct'],
                                          remove_bt=self.params_reject['remove_bt'],
                                          remove_bc=self.params_reject['remove_bc'],
                                          )
        
        # steps after rejection
        show_rej={'lower threshold':rl_sum,
                  'upper threshold':ru_sum}
        bct, raw = self._steps_post_reject(raw, bct, show_rej=show_rej)
        
        return raw, bct

    @staticmethod
    def powerperband(raw, time_window, time_window_step, freq_band):

        n_channels, n_samples, n_epochs = get_data_size(raw)
        
        # find the time windows
        i_t, time_tw = define_time_window(raw, time_window,time_window_step)
        n_tw = np.shape(i_t)[1]
        
        # Initialize variables
        powerband_tw = np.empty((n_epochs, n_channels, n_tw))
        powerband_tw[:] = np.nan

        # compute the multitaper PSD of each window directly on the data array
        # (works for raw (ch, t) and epochs (ep, ch, t); same defaults as
        # Raw.compute_psd(method='multitaper'))
        data = raw._data
        for i in range(n_tw):
            seg = data[..., i_t[0,i]:i_t[-1,i]+1]
            p, _ = psd_array_multitaper(seg, raw.info['sfreq'], fmin=freq_band[0], fmax=freq_band[1],
                                        verbose='ERROR')
            if len(np.shape(raw._data))==2:
                m = np.mean(p, axis=1)
                # p_band = np.where(m > 0, np.log10(np.maximum(m, np.finfo(float).tiny)), np.nan)
                p_band = np.log10(np.maximum(m, np.finfo(float).tiny))
                p_base = np.nanmedian(p_band)
                p_band = p_band - p_base
            else:
                m = np.mean(p, axis=2)
                p_band = np.log10(np.maximum(m, np.finfo(float).tiny))
                p_base = np.nanmedian(p_band.flatten())
                p_band = p_band - p_base
            powerband_tw[:,:,i] = p_band
            
        # interpolate to have it in the data size
        powerband = interpolate_tw(raw, powerband_tw, time_tw)
        
        # reshape
        if len(np.shape(raw._data))==2:
            powerband = np.squeeze(np.transpose(powerband,(1,2,0)), axis=2)   
               
        return powerband




class ChannelCorr(DetectionMethod):
    """Detect bad channels via low inter-channel correlation.

    Identifies channels that show systematically low correlation with the
    other channels, indicating dead/disconnected electrodes or systematic
    artifacts. In each time window, the absolute correlation of each channel
    with every other channel is computed, and the mean of its highest
    correlations is kept (as the MATLAB ``eega_tRejCorrCh``).

    Parameters
    ----------
    time_window, time_window_step : float, default=10, 5
        Window length and step in seconds.
    top_channel_corr : float, default=5
        PERCENTAGE (not a number of channels) of the highest correlations
        averaged per channel: correlations above the ``100 - top_channel_corr``
        percentile. With few channels this is very few correlations (with
        32 channels, 5 % is about 1-2).
    thresh : float, default=0.4
        Channels whose mean top correlation is below this value are rejected.

    See Also
    --------
    DetectionMethod : Base detection class.
    """
    
    def __init__(self, bad_data=None, do_reference_data=False, do_zscore=False, name=None, group_name=None, verbose=True,
                 time_window=10, time_window_step=5, top_channel_corr=5,
                 thresh=0.4, mask=0.05, update_artifacts=True,
                 remove_bct=True, remove_bt=True, remove_bc=True):
        
        super().__init__(bad_data=bad_data, 
                         do_reference_data=do_reference_data, 
                         do_zscore=do_zscore, 
                         mask=mask,
                         update_artifacts=update_artifacts,
                         remove_bct=remove_bct,
                         remove_bt=remove_bt,
                         remove_bc=remove_bc,
                         name=name,
                         group_name=group_name,
                         verbose=verbose)
        
        # Arreange parameters for computation
        self.params_compute['time_window'] = time_window
        self.params_compute['time_window_step'] = time_window_step
        self.params_compute['top_channel_corr'] = top_channel_corr
        
        # Arreange parameters for rejection
        self.params_reject['thresh'] = thresh
                 
    
    def compute(self, raw):
        
        # steps before computation
        raw = self._steps_pre_compute(raw)
        
        # Compute
        self._data = _per_segment(raw, self.chennelscorr, self.params_compute['time_window'],
                                  self.params_compute['time_window_step'], self.params_compute['top_channel_corr'],
                                  window=self.params_compute['time_window'])
        
        # steps after computation
        raw = self._steps_post_compute(raw)
        

    def reject(self, raw):
        
        # steps before rejection
        self._steps_pre_reject()
        
        # Reject data 
        thresh = [self.params_reject['thresh'], None]
        bct, rl_sum, ru_sum = reject_data(self._data.copy(), raw, thresh, 
                                          rejection='absolute',
                                          remove_bct=self.params_reject['remove_bct'],
                                          remove_bt=self.params_reject['remove_bt'],
                                          remove_bc=self.params_reject['remove_bc'],
                                          )
        
        # steps after rejection
        bct, raw = self._steps_post_reject(raw, bct, show_rej={'lower threshold': rl_sum})
        
        return raw, bct

    @staticmethod
    def chennelscorr(raw, time_window, time_window_step, top_channel_corr):

        # get the data
        n_channels, n_samples, n_epochs = get_data_size(raw)
        eeg_data = raw._data.copy()  
        if len(np.shape(raw._data))==2:
            eeg_data = np.reshape(eeg_data, (n_epochs, n_channels, n_samples))
    
        # find the time windows
        i_t, time_tw = define_time_window(raw, time_window,time_window_step)
        n_tw = np.shape(i_t)[1]
        
        # Initialize variables
        chacorr_tw = np.empty((n_epochs, n_channels, n_tw))
        chacorr_tw[:] = np.nan

        # compute excluding dead channels: constant (e.g. all zeros) in every epoch. Not a sum
        # == 0 test: a zero-mean channel (e.g. after a high-pass) can sum to exactly 0 or not
        # depending on the floating-point summation order (this excluded a live channel on Linux)
        idx_cha = np.any(np.ptp(eeg_data, axis=2) > 0, axis=0)
        for ep in range(n_epochs):
            for itw in range(n_tw):
                d = eeg_data[ep][idx_cha][:, i_t[:, itw]]  
                # compute the correlation with all channels
                channel_corr = np.abs(np.corrcoef(d))
                # remove correlation with self
                channel_corr[np.identity(np.shape(channel_corr)[0], dtype=bool)] = np.nan
                # average of the top correlation
                ptop = np.nanpercentile(channel_corr, 100 - top_channel_corr, axis=0, method='hazen')
                channel_corr[channel_corr <= np.tile(ptop, (np.sum(idx_cha), 1))] = np.nan
                average_corr = np.nanmean(channel_corr, axis=0)
                # store the data
                chacorr_tw[ep, idx_cha, itw] = average_corr


        # interpolate to have it in the data size
        chacorr = interpolate_tw(raw, chacorr_tw, time_tw)
    
        # reshape
        if len(np.shape(raw._data))==2:
            chacorr = np.squeeze(np.transpose(chacorr,(1,2,0)), axis=2)    
               
        return chacorr



class FlatChannel(DetectionMethod):
    """Detect flat/dead channels via zero or near-zero variance.

    Identifies channels with constant or near-constant values over time,
    indicating hardware failures or disconnected electrodes.

    Parameters
    ----------
    threshold : float
        Variance threshold below which to flag channel as flat.

    See Also
    --------
    DetectionMethod : Base detection class.
    """
    
    def __init__(self, bad_data=None, do_reference_data=False, do_zscore=False, name=None, group_name=None, verbose=True,
                 time_window=10, time_window_step=5, min_change=1e-7, 
                 thresh=5, mask=0, update_artifacts=True,
                 remove_bct=True, remove_bt=True, remove_bc=True):
        
        super().__init__(bad_data=bad_data, 
                         do_reference_data=do_reference_data, 
                         do_zscore=do_zscore, 
                         mask=mask,
                         update_artifacts=update_artifacts,
                         remove_bct=remove_bct,
                         remove_bt=remove_bt,
                         remove_bc=remove_bc,
                         name=name, 
                         group_name=group_name,
                         verbose=verbose)
        
        # Arreange parameters for computation
        self.params_compute['time_window'] = time_window
        self.params_compute['time_window_step'] = time_window_step
        self.params_compute['min_change'] = min_change
        
        # Arreange parameters for rejection
        self.params_reject['thresh'] = thresh
                 
    
    def compute(self, raw):
        
        # steps before computation
        raw = self._steps_pre_compute(raw)
        
        # Compute
        self._data = _per_segment(raw, self.flatchannel, self.params_compute['time_window'],
                                  self.params_compute['time_window_step'], self.params_compute['min_change'],
                                  window=self.params_compute['time_window'])
        
        # steps after computation
        raw = self._steps_post_compute(raw)
        

    def reject(self, raw):
        
        # steps before rejection
        self._steps_pre_reject()
        
        # Reject data 
        thresh = [None, self.params_reject['thresh']]
        bct, rl_sum, ru_sum = reject_data(self._data.copy(), raw, thresh,
                                          rejection='absolute',
                                          remove_bct=self.params_reject['remove_bct'],
                                          remove_bt=self.params_reject['remove_bt'],
                                          remove_bc=self.params_reject['remove_bc'],
                                          )

        # steps after rejection (only an upper threshold is used)
        bct, raw = self._steps_post_reject(raw, bct, show_rej={'upper threshold': ru_sum})
        
        return raw, bct

    @staticmethod
    def flatchannel(raw, time_window, time_window_step, min_change):
        
        # maximiun change in time windows of 5 samples 
        twind = 5/raw.info['sfreq']
        change = maxchange(raw, twind, twind/2)
        
        # check when the change is too small
        small_change = change<min_change
        
        # reshape
        n_channels, n_samples, n_epochs = get_data_size(raw)
        if len(np.shape(raw._data))==2:
            small_change = small_change[np.newaxis,:,:]
            
        # find the time windows
        i_t, time_tw = define_time_window(raw, time_window, time_window_step)
        n_tw = np.shape(i_t)[1]
        
        # Initialize variables
        proportion_small_change_tw = np.empty((n_epochs, n_channels, n_tw))
        proportion_small_change_tw[:] = np.nan

        # compute the proportion of data with a small chnage in the time windows
        for ep in range(n_epochs):
            for itw in range(n_tw):
                d = small_change[ep, :, i_t[:, itw]]  
                # propotion of data with small changes
                p = 100*(np.sum(d, axis=0)/d.shape[0])
                # store the data
                proportion_small_change_tw[ep, :, itw] = p


        # interpolate to have it in the data size
        proportion_small_change = interpolate_tw(raw, proportion_small_change_tw, time_tw)
    
        # reshape
        if len(np.shape(raw._data))==2:
            proportion_small_change = np.squeeze(np.transpose(proportion_small_change,(1,2,0)), axis=2)    
               
        return proportion_small_change


# %% CLASSES FOR MODIFYING REJECTION

class ModifyRejection:
    """Base class for post-detection artifact mask transformations.

    Applies morphological and logical operations to detection outputs,
    including masking, inclusion of short segments, and exclusion of
    segments too short to reliably process.

    Subclasses are called in sequence after detection algorithms to refine
    rejection masks before updating the artifact matrix.

    See Also
    --------
    Mask, ShortGoodSegments, ShortBadSegments : Concrete subclasses.
    """

    def __init__(self, update_artifacts=True, name=None, group_name=None, verbose=True):

        # Arreange parameters
        self.params = dict(update_artifacts=update_artifacts)
        self.name = name
        self.group_name = group_name
        self.verbose = verbose


    def _steps_pre_reject(self):
                
        if self.verbose:
            print('Modifying rejection matrix by {}...'.format(self.name))
            for k in self.params.keys():
                print('-- {}: '.format(k), self.params[k])

    def _steps_post_reject(self, bct, raw, change_to=1):

        # the active (flat) reference channels are not changed (apice.reference)
        bct = _ref.mask_bct(raw.artifacts, bct)

        # keep some info
        n = np.size(bct)
        self.rej_new = np.sum(np.logical_and(raw.artifacts.BCT==0, bct) )/ n
        self.rej = np.sum(bct) / n 
        
        # Update rejection matrix
        if self.params['update_artifacts']:
            raw.artifacts.BCT[bct==1] = change_to

        # Display the rejected data
        if self.verbose:
            print('-- Modified data: ', np.round(self.rej * 100, 2), '%')
        
        return bct, raw

class Mask(ModifyRejection):
    """Apply temporal masking around detected artifact times.

    Expands binary artifact mask by padding detected samples with surrounding
    context window to ensure complete artifact removal.

    Parameters
    ----------
    mask_length : float
        Time window in seconds to pad around detected artifacts.

    See Also
    --------
    ModifyRejection : Base post-detection class.
    """
    
    def __init__(self, mask_length=0.5, update_artifacts=True, name=None, group_name=None, verbose=True):
        
        super().__init__(update_artifacts=update_artifacts, name=name, group_name=group_name, verbose=verbose)
        
        # Arreange parameters 
        self.params['mask_length'] = mask_length
        
    def reject(self, raw):
        
        # steps before rejection
        self._steps_pre_reject()
        
        # Mask rejection matrix
        bct = self.apply_mask(raw, self.params['mask_length'])
          
        # steps after rejection
        bct, raw = self._steps_post_reject(bct, raw)
        
        return raw, bct

    @staticmethod
    def apply_mask(raw, mask_length):

        n_channels, n_samples, n_epochs = get_data_size(raw)
        mask_length = np.round(mask_length * raw.info['sfreq'])
        
        # Mask
        if len(np.shape(raw.artifacts.BCT))==2:
            _, bct = mask_bad_segments(raw.artifacts.BCT.copy(), mask_length, axis=1, breaks=_breaks(raw))
        else:
            _, bct = mask_bad_segments(raw.artifacts.BCT.copy(), mask_length, axis=2)
        
        return bct



class ShortGoodSegments(ModifyRejection):
    """Include short clean/good segments within larger detected artifacts.

    Fills isolated clean samples that fall between detected artifacts, treating
    them as artifacts to ensure continuity of bad data regions.

    Parameters
    ----------
    min_duration : float
        Minimum clean segment duration in seconds to preserve.

    See Also
    --------
    ModifyRejection : Base post-detection class.
    """

    def __init__(self, time_limit=2, update_artifacts=True, name=None, group_name=None, verbose=True):
        
        super().__init__(update_artifacts=update_artifacts, name=name, group_name=group_name, verbose=verbose)
        
        # Arreange parameters 
        self.params['time_limit'] = time_limit
        
    def reject(self, raw):
        
        # steps before rejection
        self._steps_pre_reject()
        
        # Reject short good segments
        bct = self.apply_rejection_short_good(raw, self.params['time_limit'])
                   
        # steps after rejection
        bct, raw = self._steps_post_reject(bct, raw)
        
        return raw, bct


    @staticmethod
    def apply_rejection_short_good(raw, time_limit):

        n_channels, n_samples, n_epochs = get_data_size(raw)
        time_limit = np.round(time_limit * raw.info['sfreq'])
        if n_samples <= time_limit:
            time_limit = n_samples - 1

        # Reject short good segments
        if len(np.shape(raw.artifacts.BCT))==2:
            _, bct = reject_short_good_segments(raw.artifacts.BCT.copy(), time_limit, axis=1, breaks=_breaks(raw))
        else:
            _, bct = reject_short_good_segments(raw.artifacts.BCT.copy(), time_limit, axis=2)
        
            
        return bct


class ShortBadSegments(ModifyRejection):
    """Exclude very short detected artifact segments.

    Removes detected bad samples that don't form continuous segments lasting
    at least the specified minimum duration, reducing false positives from
    brief noise spikes.

    Parameters
    ----------
    min_duration : float
        Minimum artifact segment duration in seconds to retain.

    See Also
    --------
    ModifyRejection : Base post-detection class.
    """

    def __init__(self, time_limit=2, update_artifacts=True, name=None, group_name=None, verbose=True):
        
        super().__init__(update_artifacts=update_artifacts, name=name, group_name=group_name, verbose=verbose)
        
        # Arreange parameters 
        self.params['time_limit'] = time_limit
        
    def reject(self, raw):
        
        # steps before rejection
        self._steps_pre_reject()
        
        # Keep short bad segments
        include_segments = self.apply_include_short_bad(raw, self.params['time_limit'])
                   
        # steps after rejection
        bct, raw = self._steps_post_reject(include_segments, raw, change_to=0)
        
        return raw, include_segments     


    @staticmethod
    def apply_include_short_bad(raw, time_limit):
        
        n_channels, n_samples, n_epochs = get_data_size(raw) 
        time_limit = np.round(time_limit * raw.info['sfreq'])
    
        # Determine short bad segments
        if len(np.shape(raw.artifacts.BCT))==2:
           _, include_segments = include_short_bad_segments(raw.artifacts.BCT.copy(), time_limit, axis=1,
                                                            breaks=_breaks(raw))
        else:
           _, include_segments = include_short_bad_segments(raw.artifacts.BCT.copy(), time_limit, axis=2)
        
        
        return include_segments



# %% FUNCTIONS

def maxchange(raw, time_window, time_window_step):
    """Compute local max-min amplitude difference in sliding windows.

    Parameters
    ----------
    raw : mne.io.Raw | mne.Epochs
        Input raw or epoched EEG object.
    time_window : float
        Window duration in seconds used to compute max-min differences.
    time_window_step : float
        Step size in seconds between consecutive windows.

    Returns
    -------
    maxmindiff : numpy.ndarray
        Max-min difference per channel and time sample, interpolated to the
        original data sampling grid.
    """
    
    n_channels, n_samples, n_epochs = get_data_size(raw)
    
    # find the time windows
    if time_window and time_window<(n_samples/raw.info['sfreq']):
        i_t, time_tw = define_time_window(raw, time_window,time_window_step)
        n_tw = np.shape(i_t)[1]
    else:
        i_t = np.arange(0,n_samples)
        n_tw = 1
    
    # get the data
    eeg_data = raw._data.copy()  
    if len(np.shape(raw._data))==2:
        eeg_data = np.reshape(eeg_data, (n_epochs, n_channels, n_samples))

    # comput max-min difference in time windows
    maxmindiff_tw = np.empty((n_epochs, n_channels, n_tw))
    maxmindiff_tw[:] = np.nan
    for ep in np.arange(n_epochs):
        for el in np.arange(n_channels):
            data = eeg_data[ep, el, :]
            data_time_window = data[i_t]
            maxmindiff_tw[ep, el, :] = np.max(data_time_window, axis=0) - np.min(data_time_window, axis=0)
                
    # interpolate to have it in the data size
    if time_window and time_window<(n_samples/raw.info['sfreq']):
        maxmindiff = interpolate_tw(raw, maxmindiff_tw, time_tw)
    else:
        maxmindiff = np.tile(maxmindiff_tw, (1,1,n_samples))
         
    # reshape
    if len(np.shape(raw._data))==2:
        maxmindiff = np.squeeze(np.transpose(maxmindiff,(1,2,0)), axis=2)
               
    return maxmindiff


def interpolate_tw(raw, data_tw, time_tw):
    """Interpolate time-window aligned data back to full sampling rate.

    Parameters
    ----------
    raw : mne.io.Raw | mne.Epochs
        Raw object with original sampling rate.
    data_tw : numpy.ndarray
        Time-window aggregated data.
    time_tw : numpy.ndarray
        Time points corresponding to windows.

    Returns
    -------
    data_interp : numpy.ndarray
        Interpolated data at original sampling rate.
    """
    n_channels, n_samples, n_epochs = get_data_size(raw)
    
    data = np.empty((n_epochs, n_channels, n_samples))
    data[:]= np.nan
    idx_t = np.logical_and(raw.times>=time_tw[0], raw.times<=time_tw[-1])
    idx_ini = raw.times<time_tw[0] 
    idx_end = raw.times>time_tw[-1]
    for ep in np.arange(n_epochs):
        for el in np.arange(n_channels):
            if np.sum(np.isnan(data_tw[ep, el, :]))==len(time_tw):
                continue
            d = data_tw[ep, el, :].flatten()
            f = interpolate.interp1d(time_tw, d, kind='linear')
            dnew = f(raw.times[idx_t])
            data[ep,el,idx_t] = dnew
            data[ep,el,idx_ini] = dnew[0]
            data[ep,el,idx_end] = dnew[-1]
 
    return data

def define_time_window(raw, time_window, time_window_step):
    """Define sliding time windows for feature extraction.

    Parameters
    ----------
    raw : mne.io.Raw | mne.Epochs
        Raw object with sampling rate and duration info.
    time_window : float
        Window duration in seconds.
    time_window_step : float
        Step size in seconds between window starts.

    Returns
    -------
    time_windows : numpy.ndarray
        Start and end indices for each window.
    time_points : numpy.ndarray
        Time values (seconds) at window centers.
    """
    
    n_channels, n_samples, n_epochs = get_data_size(raw)

    time_window = int(np.round(time_window * raw.info['sfreq']))
    time_window_step = max(1, int(np.round(time_window_step * raw.info['sfreq'])))
    n_time_window = int(np.round((n_samples - time_window + 1) / time_window_step) + 1)
    if time_window >= n_samples or n_time_window <= 0:
        # window longer than the data: use the whole data as a single window
        warnings.warn('The time window is longer than the data; using a single window.')
        i_t = np.arange(0,n_samples)
        i_t = i_t[:,np.newaxis]
        time_window = n_samples
    else:
        # Indices of the window limits
        i_t = np.asarray((np.round(np.linspace(0, n_samples - time_window, n_time_window))), dtype=int)
        i_t = np.asarray(np.tile(i_t, (time_window, 1)) + np.tile(np.arange(time_window), (len(i_t), 1)).T,
                         dtype=int)
    
    # time verctor for the half of the time window
    time_tw = (i_t[0,:] + time_window/2)/raw.info['sfreq'] + raw.times[0]
    
    return i_t, time_tw

def data_transformation(data, transform, yeojohnson_lambda=None):
    """Apply nonlinear transformation to data for artifact detection.

    Parameters
    ----------
    data : numpy.ndarray
        Input signal array.
    transform : str
        Transformation to apply ('log', 'sqrt', 'power', 'yeojohnson', 'none').
    yeojohnson_lambda : float | None, default=None
        Lambda parameter for Yeo-Johnson transformation.

    Returns
    -------
    data_transformed : numpy.ndarray
        Transformed data.
    """

    if transform not in ['sqrt', 'cbrt', 'log', 'yeojohnson', None]:
        raise Exception("transform can take one of these values ['sqrt', 'cbrt', 'log', 'yeojohnson', None]")
    
    if transform is None:
        return data
    if transform=='sqrt':
        print("Applying square root transformation")
        data = np.sqrt(data)
    if transform=='cbrt':
        print("Applying cube root transformation")
        data = np.cbrt(data)
    if transform=='log':
        print("Applying log transformation")
        data = np.log(data)
    if transform=='yeojohnson':
        if yeojohnson_lambda is None:
            raise Exception("yeojohnson_lambda is required when using yeojohnson transformation")
        print(f"Applying Yeo-Johnson transformation with lambda={yeojohnson_lambda}")
        data = yeojohnson(data, lmbda=yeojohnson_lambda)
        
    return data

def reject_data(data, raw, thresh, transform=None, yeojohnson_lambda=None, iq_half=False, rejection='absolute', remove_bt=True, remove_bct=True, remove_bc=True, key=None):
    """Detect artifacts by thresholding signal data.

    Applies optional transformation and thresholding (absolute or relative)
    to identify bad channels and time points.

    Parameters
    ----------
    data : numpy.ndarray
        Input signal (channels x time).
    raw : mne.io.Raw | mne.Epochs
        Raw object with artifact matrix.
    thresh : float
        Amplitude or statistical threshold.
    transform : str | None, default=None
        Data transformation before thresholding.
    yeojohnson_lambda : float | None, default=None
        Lambda for Yeo-Johnson transform.
    iq_half : bool, default=False
        Use IQR/2 for relative thresholding.
    rejection : str, default='absolute'
        Rejection type ('absolute' or 'relative').
    remove_bt : bool, default=True
        Include bad-time mask in result.
    remove_bct : bool, default=True
        Include bad-channel-time mask in result.
    remove_bc : bool, default=True
        Include bad-channel mask in result.
    key : dict | None, default=None
        Identity of the detector call (``thresholds.detector_key``), used to
        store / reuse the relative limits (see ``apice.thresholds``).

    Returns
    -------
    bct : numpy.ndarray
        Bad-channel-time binary mask.
    """

    possible_rejection = ['absolute', 'outliers_all', 'outliers_per_channel']
    if rejection not in possible_rejection:
        raise Exception("rejection can take one of these values {}".format(possible_rejection))
            
    if rejection=='absolute':
        return reject_absolute(data, thresh, iq_half=iq_half)
  
    if rejection=='outliers_per_channel':
        data = data_transformation(data, transform, yeojohnson_lambda)
        return reject_relative_per_cha(data, raw.artifacts, thresh, iq_half=iq_half, remove_bt=remove_bt, remove_bct=remove_bct, key=key)
    
    if rejection=='outliers_all':
        data = data_transformation(data, transform, yeojohnson_lambda)
        return reject_relative(data, raw.artifacts, thresh, iq_half=iq_half, remove_bt=remove_bt, remove_bct=remove_bct, remove_bc=remove_bc, key=key)
    


def reject_relative_per_cha(data, art, thresh, iq_half=False, remove_bt=True, remove_bct=True, key=None):
    """Detect artifacts via per-channel relative thresholding.

    Computes channel-wise quantile statistics and flags samples exceeding
    threshold relative to channel IQR.

    Parameters
    ----------
    data : numpy.ndarray
        Input signal (channels x time).
    art : Artifacts
        Artifact matrix container.
    thresh : float
        IQR multiple for thresholding (e.g., 2 = 2x IQR above Q3).
    iq_half : bool, default=False
        Use IQR/2 instead of full IQR.
    remove_bt : bool, default=True
        Include bad-time mask in computation.
    remove_bct : bool, default=True
        Include bad-channel-time mask in computation.

    Returns
    -------
    bct : numpy.ndarray
        Bad-channel-time binary mask.
    """
        
    if iq_half:
        if _is_number(thresh):
            thresh= [thresh]
        if len(thresh)>1:
            raise Exception("a unique threshold is required when using iq_half=True")
        
    else:
        if _is_number(thresh):
            raise Exception("two thresholds are required")
        if len(thresh)!=2:
            raise Exception("two thresholds are required")
        
            
    n_channels = art.n_channels
    n_samples = art.n_samples
    n_epochs = art.n_epochs
    
    threshold_matrix = np.empty((n_channels,2))
    threshold_matrix[:] = np.nan
    
    data_to_reject = np.full((n_epochs, n_channels, n_samples), False)
    bct = art.BCT.copy()
    bt = art.BT.copy()
    
    if len(np.shape(art.BCT))==2:
        data = np.reshape(data,(n_epochs,n_channels,n_samples))
        bct = np.reshape(bct,(n_epochs,n_channels,n_samples))
        bt = np.reshape(bt,(n_epochs,1,n_samples))
        
    # mark as nan data already rejected, and the active (flat) reference channels
    data_rej = data.copy()
    if remove_bct:
        data_rej[bct==1] = np.nan    
    if remove_bt:
        data_rej[np.tile(bt,(1,n_channels,1))==1] = np.nan    
    _ref.exclude_from_stats(art, data_rej)
    
    # limits per channel (NaN: no data to compute them)
    for el in np.arange(n_channels):

        d = data_rej[:,el,:].flatten()
        if np.sum(~np.isnan(d))==0: # no data to compute the threshold
            continue
        if iq_half:
            perc = np.nanpercentile(np.abs(d), 50, method='hazen')
            IQ = 2 * perc # Get the half distribution centered at zero
            t_u = perc + thresh[0] * IQ
            t_l = -t_u
        else:
            perc = np.nanpercentile(d, [25, 75], method='hazen')
            IQ = perc[1] - perc[0]
            if thresh[0] is not None:   # 0 is a real threshold
                t_l = perc[0] + thresh[0] * IQ
            else:
                t_l = -np.inf
            if thresh[1] is not None:   # 0 is a real threshold
                t_u = perc[1] + thresh[1] * IQ
            else:
                t_u = np.inf
        threshold_matrix[el,0] = t_l
        threshold_matrix[el,1] = t_u

    # stored limits (art.threshold_mode: record / reuse, see apice.thresholds)
    t_lo, t_up = _resolve_thresholds(art, key, 'per_channel', list(getattr(art, 'ch_names', [])),
                                     threshold_matrix[:, 0], threshold_matrix[:, 1])
    threshold_matrix[:, 0], threshold_matrix[:, 1] = t_lo, t_up

    # reject
    ru_sum = 0  # upper threshold
    rl_sum = 0  # lower threshold
    for el in np.arange(n_channels):
        t_l, t_u = threshold_matrix[el, 0], threshold_matrix[el, 1]
        if np.isnan(t_l) and np.isnan(t_u):  # no limits for this channel
            continue
        data_to_reject[:,el,:] = np.logical_or(data[:,el,:] < t_l, data[:,el,:] > t_u)
        rl_sum = rl_sum + np.sum(data[:,el,:].copy().flatten() < t_l)
        ru_sum = ru_sum + np.sum(data[:,el,:].copy().flatten() > t_u)

    if len(np.shape(art.BCT))==2:
        data_to_reject = np.squeeze(np.transpose(data_to_reject,(1,2,0)))
        data = np.squeeze(np.transpose(data,(1,2,0)))
        
    return data_to_reject, rl_sum, ru_sum


def reject_relative(data, art, thresh, iq_half=False, remove_bt=True, remove_bct=True, remove_bc=True, key=None):
    """Detect artifacts via global relative thresholding.

    Computes global quantile statistics across all channels and time points,
    then flags samples exceeding threshold relative to distribution.

    Parameters
    ----------
    data : numpy.ndarray
        Input signal (channels x time).
    art : Artifacts
        Artifact matrix container.
    thresh : float
        IQR multiple for thresholding.
    iq_half : bool, default=False
        Use IQR/2 instead of full IQR.
    remove_bt : bool, default=True
        Include bad-time mask in computation.
    remove_bct : bool, default=True
        Include bad-channel-time mask in computation.
    remove_bc : bool, default=True
        Include bad-channel mask in computation.

    Returns
    -------
    bct : numpy.ndarray
        Bad-channel-time binary mask.
    """
        
    if iq_half:
        if _is_number(thresh):
            thresh= [thresh]
        if len(thresh)>1:
            raise Exception("a unique threshold is required when using iq_half=True")
        
    else:
        if _is_number(thresh):
            raise Exception("two thresholds are required")
        if len(thresh)!=2:
            raise Exception("two thresholds are required")
        
            
    n_channels = art.n_channels
    n_samples = art.n_samples
    n_epochs = art.n_epochs
    
    threshold_matrix = np.empty((1,2))
    threshold_matrix[:] = np.nan
    
    bct = art.BCT.copy()
    bt = art.BT.copy()
    bc = art.BC.copy()
    
    if len(np.shape(art.BCT))==2:
        data = np.reshape(data,(n_epochs,n_channels,n_samples))
        bct = np.reshape(bct,(n_epochs,n_channels,n_samples))
        bt = np.reshape(bt,(n_epochs,1,n_samples))
        bc = np.reshape(bc,(n_epochs,n_channels,1))
        
    # mark as nan data already rejected, and the active (flat) reference channels
    data_rej = data.copy()
    if remove_bct:
        data_rej[bct==1] = np.nan    
    if remove_bt:
        data_rej[np.tile(bt,(1,n_channels,1))==1] = np.nan    
    _ref.exclude_from_stats(art, data_rej)
    if remove_bc:
        data_rej[np.tile(bc,(1,1,n_samples))==1] = np.nan       
    
    if np.sum(~np.isnan(data_rej.flatten()))==0 and getattr(art, 'threshold_mode', None) != 'reuse':
        # no data to compute the threshold
        data_to_reject = np.full(np.shape(data), False)
        rl_sum = 0  # lower threshold
        ru_sum = 0  # upper threshold
        if len(np.shape(art.BCT))==2:
            data_to_reject = np.squeeze(np.transpose(data_to_reject,(1,2,0)))
        return data_to_reject, rl_sum, ru_sum

    # reject
    if np.sum(~np.isnan(data_rej.flatten()))==0:
        t_l, t_u = np.nan, np.nan   # reuse: only stored limits can apply
    elif iq_half:
        perc = np.nanpercentile(np.abs(data_rej.flatten()), 50, method='hazen')
        IQ = 2 * perc # Get the half distribution centered at zero
        t_u = perc + thresh[0] * IQ
        t_l = -t_u
    else:
        perc = np.nanpercentile(data_rej.flatten(), [25,75], method='hazen')
        IQ = perc[1] - perc[0]
        if thresh[0] is not None:   # 0 is a real threshold
            t_l = perc[0] + thresh[0] * IQ   
        else:
            t_l = -np.inf   
        if thresh[1] is not None:   # 0 is a real threshold
            t_u = perc[1] + thresh[1] * IQ
        else:
            t_u = np.inf

    # stored limits (art.threshold_mode: record / reuse, see apice.thresholds)
    t_l, t_u = _resolve_thresholds(art, key, 'all', list(getattr(art, 'ch_names', [])),
                                   np.array([t_l], float), np.array([t_u], float))
    t_l, t_u = float(t_l[0]), float(t_u[0])
    if np.isnan(t_l) and np.isnan(t_u):
        t_l, t_u = -np.inf, np.inf

    data_to_reject = np.logical_or(data < t_l, data > t_u)
    threshold_matrix[0,0] = t_l
    threshold_matrix[0,1] = t_u
    
    rl_sum = np.sum(data.copy().flatten() < t_l)
    ru_sum = np.sum(data.copy().flatten() > t_u)
    
    if len(np.shape(art.BCT))==2:
        data_to_reject = np.squeeze(np.transpose(data_to_reject,(1,2,0)))
        data = np.squeeze(np.transpose(data,(1,2,0)))
      
    return data_to_reject, rl_sum, ru_sum


def reject_absolute(data, thresh, iq_half=False):
    """Detect artifacts via absolute amplitude thresholding.

    Flags samples exceeding specified amplitude threshold regardless of
    local statistics.

    Parameters
    ----------
    data : numpy.ndarray
        Input signal (channels x time).
    thresh : float
        Absolute amplitude threshold in microvolts.
    iq_half : bool, default=False
        (Unused, for API compatibility.)

    Returns
    -------
    bct : numpy.ndarray
        Bad-channel-time binary mask.
    """
        
    if iq_half:
        if _is_number(thresh):
            thresh= [thresh]
        thresh = list(thresh)
        if len(thresh)>1:
            raise Exception("a unique threshold is required when using iq_half=True")
        if thresh[0] is None:   # 0 is a real threshold
            thresh[0] = np.inf
    else:
        if _is_number(thresh):
            raise Exception("two thresholds are required")
        if len(thresh)!=2:
            raise Exception("two thresholds are required")
        
    threshold_matrix = np.empty((1,2))
    threshold_matrix[:] = np.nan
    
    # reject
    if iq_half:
        t_u = thresh[0]
        t_l = -t_u
    else:
        if thresh[0] is not None:   # 0 is a real threshold
            t_l = thresh[0]
        else:
            t_l = -np.inf
        if thresh[1] is not None:   # 0 is a real threshold
            t_u = thresh[1]
        else:
            t_u = np.inf
    
    data_to_reject = np.logical_or(data < t_l, data > t_u)
    threshold_matrix[0,0] = t_l
    threshold_matrix[0,1] = t_u
    
    rl_sum = np.sum(data.copy().flatten() < t_l)
    ru_sum = np.sum(data.copy().flatten() > t_u)
    
    return data_to_reject, rl_sum, ru_sum


def remove_bad_data(raw, bad_data=None, artifact_type='all', verbose=True):
    """Extract data excluding specified artifact types.

    Parameters
    ----------
    raw : mne.io.Raw | mne.Epochs
        Raw object with artifact matrix.
    bad_data : str | None, default=None
        What to do with the bad data ('replace by nan', 'replace by zero', 'replace by mean', None).
    artifact_type : str, default='all' 
        Which artifacts to exclude using the rejection matrices ('bct', 'bc', 'bt', 'all').
    verbose : bool, default=True
        Print exclusion statistics.

    Returns
    -------
    data_clean : numpy.ndarray
        Data with specified artifacts removed.
    """
    
    if bad_data not in ['replace by nan', 'replace by zero', 'replace by mean', None]:
        raise ValueError("Invalid value for bad_data parameter.")
    
    if artifact_type not in ['all', 'bct', 'bt', 'bc', 'BTBC']:
        raise ValueError("Invalid value for artifact_type parameter.")
    
    if bad_data is None:
        return raw._data.copy()
    
    if not hasattr(raw, 'artifacts'):
        raise Exception("The raw/epochs object should have an 'artifacts' attribute to use the bad_data parameter.")
    
    n_channels, n_samples, n_epochs = get_data_size(raw)
    data_to_remove = np.full(np.shape(raw._data), False)

    # Setting up the indexes of the data to be removed
    if artifact_type.lower() in ['all', 'bct']:
        data_to_remove[raw.artifacts.BCT==1] = True
    if artifact_type.lower() in ['all', 'btbc', 'bt'] and hasattr(raw.artifacts,'BT'):
        if np.size(np.shape(raw.artifacts.BT)) == 2:
            bt = np.tile(raw.artifacts.BT, (n_channels, 1))
        elif np.size(np.shape(raw.artifacts.BT)) == 3:
            bt = np.tile(raw.artifacts.BT, (1, n_channels, 1))    
        data_to_remove[bt] = True
    if artifact_type.lower() in ['all', 'btbc', 'bc'] and hasattr(raw.artifacts,'BC'):
        if np.size(np.shape(raw.artifacts.BC)) == 2:
            bc = np.tile(raw.artifacts.BC, (1, n_samples))
        elif np.size(np.shape(raw.artifacts.BC)) == 3:
            bc = np.tile(raw.artifacts.BC, (1, 1, n_samples)) 
        data_to_remove[bc] = True

    # Removing bad data
    n_bad_data = np.sum(data_to_remove)
    eeg_data = raw._data.copy()
    if n_bad_data > 0:
        # Warning message
        if verbose:
            print('\nPercentage of bad data from overall data: ',
                    n_bad_data, ' samples out of ', np.size(data_to_remove),
                    '(', np.round(n_bad_data / np.size(data_to_remove) * 100, 2), '%)')
            message = {
                None: '--> Bad data will be retained',
                'replace by nan': '--> Bad data will be replaced by NaNs',
                'replace by zero': '--> Bad data will be replaced by zeros',
                'replace by mean': '--> Bad data will be replaced by the mean over all epochs',
            }
            print(message[bad_data])
        # Replace bad data
        if bad_data == 'replace by nan':
            eeg_data[data_to_remove] = np.nan
        if bad_data == 'replace by zero':
            eeg_data[data_to_remove] = 0
        if bad_data == 'replace by mean':
            M = np.nanmean(eeg_data, axis=0)
            sdD = np.nanstd(M)
            sdM = np.nanstd(eeg_data)
            M = M * sdD / sdM
            M = np.tile(M, (n_epochs, 1, 1))
            eeg_data[data_to_remove] = M[data_to_remove]
    
    return eeg_data


def _set_reference(raw, bad_data=None):
    """Apply average reference to data, excluding bad channels/times.

    Parameters
    ----------
    raw : mne.io.Raw | mne.Epochs
        Raw object.
    bad_data : str | None, default=None
        Artifact type to exclude from reference computation.

    Returns
    -------
    raw : mne.io.Raw | mne.Epochs
        Raw object with referenced data.
    reference : numpy.ndarray
        Reference signal used for subtraction.
    """
    n_channels, n_samples, n_epochs = get_data_size(raw)
    
    # Remove bad data
    good_data = remove_bad_data(raw, bad_data=bad_data)

    # Reference to the mean
    if len(np.shape(raw._data))==2:
        reference = np.zeros(good_data.shape[1])
        idx_t_good = np.sum(np.isnan(good_data)==False, axis=0)>1
        reference[idx_t_good] = np.nanmean(good_data[:, idx_t_good], axis=0)
        eeg_data = raw._data.copy() - np.tile(reference, (n_channels, 1))
    
    else:
        # one reference time course per epoch: shape (n_epochs, n_samples),
        # as expected by _return_data_after_referencing
        eeg_data = raw._data.copy()
        reference = np.zeros((n_epochs, n_samples))
        for ep in range(n_epochs):
            idx_t_good = np.sum(np.isnan(good_data[ep])==False, axis=0)>1
            reference[ep, idx_t_good] = np.nanmean(good_data[ep][:, idx_t_good], axis=0)
            eeg_data[ep] = eeg_data[ep] - reference[ep][np.newaxis, :]
    
    raw._data = eeg_data.copy()
    if np.isnan(reference).any():
        warnings.warn('The reference contains NaN values, that propagate to the EEG data.')

    return raw, reference


def _compute_z_score(raw, bad_data=None):
    """Apply z-score standardization to data.

    Parameters
    ----------
    raw : mne.io.Raw | mne.Epochs
        Raw object.
    bad_data : str | None, default=None
        Artifact type to exclude from standardization computation.

    Returns
    -------
    raw : mne.io.Raw | mne.Epochs
        Raw object with z-scored data.
    sd : numpy.ndarray
        Standard deviation per channel (for restoring original scale).
    """

    n_channels, n_samples, n_epochs = get_data_size(raw)

    # Remove bad data
    good_data = remove_bad_data(raw, bad_data=bad_data)

    # Compute the standard deviation
    if len(np.shape(good_data))==3:
        good_data = np.transpose(good_data,(1,2,0))
    good_data = np.reshape(good_data, (n_channels, n_samples * n_epochs))
    with warnings.catch_warnings():
        # all-NaN channels (fully rejected) are handled just below
        warnings.simplefilter("ignore", category=RuntimeWarning)
        sd = np.nanstd(good_data, axis=1)
        sd[np.isnan(sd)] = np.nanmean(sd)
    # A flat channel has sd == 0; dividing by it would turn the channel into
    # NaN permanently (restoring multiplies NaN by 0). Leave it unscaled.
    sd[~np.isfinite(sd) | (sd <= 0)] = 1.0

    # Reshape and replicate variables
    if len(np.shape(raw._data))==3:
        sd_ = np.reshape(sd, (1, n_channels, 1))
        sd_ = np.tile(sd_, (n_epochs, 1, n_samples))
    else:    
        sd_ = np.reshape(sd, (n_channels, 1))
        sd_ = np.tile(sd_, (1, n_samples))
    
    # raw data with z-score
    raw._data = np.divide(raw._data.copy(), sd_)

    if np.isnan(sd).any():
        warnings.warn('The standard deviation contains NaN values, that propagate to the EEG data.')
    
    return raw, sd


def _return_data_after_zscore(raw, sd):
    """Restore original data scale from z-scores.

    Parameters
    ----------
    raw : mne.io.Raw | mne.Epochs
        Raw object with z-scored data.
    sd : numpy.ndarray
        Original standard deviations per channel.

    Returns
    -------
    raw : mne.io.Raw | mne.Epochs
        Raw object with original scale restored.
    """
    n_channels, n_samples, n_epochs = get_data_size(raw)
    
    if len(np.shape(raw._data))==3:
        sd_ = np.reshape(sd, (1, n_channels, 1))
        sd_ = np.tile(sd_, (n_epochs, 1, n_samples))
    else:    
        sd_ = np.reshape(sd, (n_channels, 1))
        sd_ = np.tile(sd_, (1, n_samples))
        
    # Compute for the original continuous data
    raw._data = np.multiply(raw._data, sd_) 
    
    return raw

def _return_data_after_referencing(raw, reference):
    """Remove average reference from data.

    Parameters
    ----------
    raw : mne.io.Raw | mne.Epochs
        Raw object with referenced data.
    reference : numpy.ndarray
        Reference signal to add back.

    Returns
    -------
    raw : mne.io.Raw | mne.Epochs
        Raw object with reference removed (restoring individual channel biases).
    """
    n_channels, n_samples, n_epochs = get_data_size(raw)
    if len(np.shape(raw._data))==2:
        temp = np.tile(reference, (n_channels, 1))
        raw._data = raw._data + temp
    else:
        temp = np.tile(reference[:,np.newaxis,:], (1, n_channels, 1))
        raw._data = raw._data + temp
    return raw


