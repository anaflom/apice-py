# APICE Pipeline — Documentation

> **Companion to the [tutorial notebook](../apice_tutorial.ipynb).** For installation and quickstart see the [README](../README.md).

---

## Index

**Part A — Conceptual Pipeline Overview**

1. [Preprocessing Pipeline](#1-preprocessing-pipeline)
   - [1.1 Filtering](#11-filtering)
   - [1.2 Artifact Detection](#12-artifact-detection)
     - [The Rejection Matrices](#the-rejection-matrices)
     - [Algorithm Groups and Cycles](#algorithm-groups-and-cycles)
     - [Detection Algorithms](#detection-algorithms)
     - [Inferring Bad Channels and Bad Times](#inferring-bad-channels-and-bad-times)
   - [1.3 ICA (Optional)](#13-ica-optional)
   - [1.4 Artifact Correction](#14-artifact-correction)
     - [Target PCA](#target-pca)
     - [Segment-wise Spline Interpolation](#segment-wise-spline-interpolation)
     - [Channel-wise Spline Interpolation](#channel-wise-spline-interpolation)
   - [1.5 Default Preprocessing Sequence](#15-default-preprocessing-sequence)
   - [1.6 Differences from the Original APICE (MATLAB)](#16-differences-from-the-original-apice-matlab)
   - [1.7 Recording Boundaries](#17-recording-boundaries)
2. [Segmentation Pipeline](#2-segmentation-pipeline)
   - [2.1 Epoching and Artifact Transfer](#21-epoching-and-artifact-transfer)
   - [2.2 Epoch-level BC/BT Derivation](#22-epoch-level-bcbt-derivation)
   - [2.3 Per-epoch Channel Interpolation](#23-per-epoch-channel-interpolation)
   - [2.4 Bad Epoch Definition](#24-bad-epoch-definition)
   - [2.5 Evoked Response Computation](#25-evoked-response-computation)

**Part B — Technical Reference**

3. [Data Structures](#3-data-structures)
   - [Plain MNE objects + Artifacts](#plain-mne-objects--artifacts)
   - [Former classes RawAPICE / EpochsAPICE](#former-classes-rawapice--epochsapice)
4. [Artifact Structure Classes](#4-artifact-structure-classes)
5. [Detection Algorithm Classes](#5-detection-algorithm-classes)
6. [Configuration and Execution](#6-configuration-and-execution)
   - [ArtifactsConfiguration](#artifactsconfiguration)
   - [JSON Configuration Schema](#json-configuration-schema)
   - [run_algorithms Execution Flow](#run_algorithms-execution-flow)
7. [Artifact Correction Classes](#7-artifact-correction-classes)
8. [IO Functions](#8-io-functions)
9. [ERP Statistics](#9-erp-statistics)
10. [Reports and Summaries](#10-reports-and-summaries)

---

## Part A — Conceptual Pipeline Overview

---

### 1. Preprocessing Pipeline

The APICE preprocessing pipeline converts raw EEG into clean, artifact-labelled data ready for segmentation. When called via `run_preprocessing` (batch mode) the pipeline proceeds in three phases: (1) initial structural preprocessing and filtering; (2) optional ICA-based component removal; (3) the APICE artifact detection and correction loop. `preprocess_apice_default` covers phase 3 only and can be called directly on already-preprocessed data.

---

#### 1.1 Filtering

Three filter stages run before artifact processing:

1. **High-pass filter** (default 0.1 Hz) — removes slow baseline drifts. A minimal high-pass is always applied because many detection algorithms assume a reasonably stationary signal.
2. **ZapLine notch filter** (optional) — removes line noise (50 or 60 Hz) and its harmonics using a spatial filter ([de Cheveigné 2020](https://doi.org/10.1016/j.neuroimage.2019.116356)). Preferred over a classic notch filter because it does not distort neighbouring frequencies.
3. **Low-pass filter** (default 40 Hz) — removes high-frequency content unrelated to EEG.

> Within `preprocess_apice_default`, detection algorithms can optionally operate on a separately filtered copy of the data (see `l_freq_artifacts`, `h_freq_artifacts`), allowing detection at a different bandwidth than the final preprocessed output.

---

#### 1.2 Artifact Detection

##### The Rejection Matrices

All artifact information is stored in boolean matrices attached to the data object (`raw.artifacts`):

| Matrix | Shape (raw) | Shape (epochs) | Meaning |
|--------|-------------|----------------|---------|
| **BCT** | `(n_channels, n_samples)` | `(n_epochs, n_channels, n_samples)` | A specific channel at a specific time sample is artifactual |
| **BC**  | `(n_channels, 1)` | `(n_epochs, n_channels, 1)` | A channel is globally bad |
| **BT**  | `(1, n_samples)` | `(n_epochs, 1, n_samples)` | A time sample is bad across all (functional) channels |
| **BE**  | — | `(n_epochs, 1, 1)` | An entire epoch is rejected (epochs only) |
| **CCT** | `(n_channels, n_samples)` | `(n_epochs, n_channels, n_samples)` | A sample was repaired by a correction algorithm |

BCT is the primary mask produced directly by detection algorithms. BC and BT are derived from BCT as described [below](#inferring-bad-channels-and-bad-times). All algorithms accumulate results into BCT using a logical OR — a sample, once marked bad, stays bad unless the matrix is explicitly reset.

---

##### Algorithm Groups and Cycles

Detection algorithms are organised into named **groups** run in sequence. Within each group the execution proceeds in three phases:

**1 — Compute (once per group)**

Every detection algorithm calls `compute(raw)` to build a feature matrix from the current data (amplitude, variance, spectral power, etc.). This expensive step runs only once per group, before the rejection loop.

**2 — Rejection loop (up to `max_loops` iterations)**

At each iteration every algorithm calls `reject(raw)`, which applies its threshold to the pre-computed feature and returns a per-sample BCT mask. Results of all algorithms within the group are OR-combined into `bct_new`, which is then OR-merged into the cumulative `raw.artifacts.BCT`.

Iterating matters because rejection interacts with itself: once some bad channels and bad times are identified, later rejection passes operate on a cleaner signal and may flag additional artifacts that were masked before. The loop terminates early once the newly rejected fraction falls below `min_rejection` (provided `min_loops` have already run), avoiding unnecessary passes on converged data.

**3 — Post-detection (once per group)**

A separate set of algorithms (`post_detection=True`) runs once after the loops. These do not detect new artifacts but clean up the rejection matrix — for example, filling short good intervals surrounded by bad data, or applying a temporal buffer around bad segments.

**4 — Derive BC and BT** (if `define_bcbt=True`)

After a group completes, BC and BT are recomputed from BCT using the fixed-point algorithm described below, making the updated masks available to the next group.

This design makes detection adaptive: early groups typically run lenient detectors that flag obvious artifacts; derived BC/BT exclude these from subsequent computations, making later or stricter detectors more precise.

---

##### Detection Algorithms

All algorithms share a common interface via the `DetectionMethod` base class: `compute(raw)` pre-computes the feature, `reject(raw)` applies the threshold. Each can optionally average-reference the data (`do_reference_data=True`) or z-score across channels (`do_zscore=True`) before computing the feature.

| Class | Detects | How |
|-------|---------|-----|
| `Amplitude` | Samples with abnormally large or small absolute amplitude | Thresholds raw amplitude; supports absolute or IQR-relative thresholds per channel |
| `RunningAverage` | Local amplitude anomalies and rapid fluctuations | Computes two sliding averages with different window widths (fast and slow); flags samples where the fast average deviates from the slow baseline, or where the fast average itself is too large |
| `TimeVariance` | Time windows with unusually high variance | Slides a window across time; flags windows where variance is a statistical outlier across channels and epochs |
| `MaxChange` | Rapid transient jumps (electrode pops, glitches) | Computes the maximum consecutive sample-to-sample amplitude difference within a short window; flags outlier windows |
| `CrossElectrodesOutlier` | Samples that are spatially atypical across channels | Z-scores each time window across all channels; flags channel-time points that deviate too far from the cross-channel distribution — sensitive to localised but temporally extended bursts |
| `Power` | Anomalous spectral power in a specified frequency band | Estimates power in short windows; flags windows exceeding a threshold — useful for residual line noise, muscle activity, or broadband bursts |
| `ChannelCorr` | Channels poorly correlated with their neighbours | Computes mean top-*k* correlation with spatially adjacent channels in sliding windows; flags channels that are consistently uncorrelated — detects dead, shorted, or malfunctioning electrodes |
| `FlatChannel` | Flat or dead channels | Computes the proportion of near-zero-change samples within sliding windows; flags channels with an anomalously high flat-sample proportion |

Post-detection modifiers (not detection algorithms):

| Class | Purpose |
|-------|---------|
| `Mask` | Extends bad segments by a temporal buffer on each side |
| `ShortGoodSegments` | Absorbs short good intervals surrounded by bad data into the rejection |
| `ShortBadSegments` | Removes (un-marks) bad segments shorter than a minimum duration |

---

##### Inferring Bad Channels and Bad Times

After each detection group, `define_bcbt_functional` converts the cumulative BCT into BC and BT via **fixed-point iteration**:

1. Initialise: BC = manually forced bad channels, BT = empty.
2. Repeat until convergence:
   - **Update BT**: for each time sample, compute the fraction of *non-BC channels* flagged in BCT. Flag the sample as BT if the fraction exceeds `thresh_bad_times`.
   - **Update BC**: for each channel, compute the fraction of *non-BT samples* flagged in BCT. Flag the channel as BC if the fraction exceeds `thresh_bad_channels`.
3. Stop when neither BC nor BT changes.

The convergence guarantee is important: at the fixed point, every BC channel truly exceeds the threshold when computed over non-BT time, and every BT sample truly exceeds the threshold when computed over non-BC channels. This mutual consistency is not guaranteed by multi-cycle approaches that apply progressively stricter thresholds without iterating to convergence.

##### Reference Channels

A recorded reference channel (e.g. `VREF` of EGI nets) is flat (zero) while the data are in their original reference. APICE must not mark it bad, count it as a bad channel when deriving bad times, or interpolate it. The reference channels are declared once, `ArtifactsRaw.from_raw(raw, reference_channels=['VREF'])` (`reference_channels` in `run_preprocessing` / `preprocess_apice_default`); they are saved in the sidecar and passed on to the epochs at segmentation. Before every step APICE checks which of them are still flat in the data (`apice.reference`); only those are *active*:

- the detectors never mark them, and their data are left out of the statistics of the relative thresholds;
- they are not counted when BC and BT are derived; they are never bad channels (a manual bad mark on them is ignored, with a warning, while they are active); their BCT row equals BT, so that the bad-data percentages stay comparable across channels;
- the corrections therefore never interpolate them; the segment-wise spline uses them as good neighbours (their value, 0, is the true potential at the reference);
- ICA (`clean_ica`, `reference_channels`) leaves them out of the fit in the original reference, and keeps them in the fit and re-references back to them when it is fitted in average reference (`original_ref_channels`; `exclude_ica` / `original_ref_channels` given explicitly still take precedence).

After re-referencing (average reference in the segmentation, linked mastoids, ...) they are no longer flat and become normal channels. A channel that is zero everywhere and not declared is reported in the log (it is probably the reference). The former explicit step `deal_with_reference_channels`, run after each detection, is replaced by this handling: within a detection step the reference no longer counts as a bad channel when bad times are derived, nor leaves the threshold statistics only after a first detector marked it.

---

#### 1.3 ICA (Optional)

ICA-based component removal is an optional step (`apply_ica=True` in `run_preprocessing`) that runs **before** the main APICE artifact detection and correction pipeline. It is implemented in `clean_ica` (in `apice/ica.py`).

**Purpose:** Remove physiological noise sources (eye blinks, muscle, cardiac, line noise) that are pervasive across the recording and therefore not well handled by the sample-level rejection approach — particularly systematic blink activity and cardiac artifacts.

**Pre-ICA artifact detection (on a working copy)**

Before fitting ICA, a copy of the data is made and a dedicated detection pass is run on it to identify segments that should be *excluded from the ICA fit*. The algorithms used (defined by `detect_for_ica_config.json`) are:

| Group | Algorithms | Purpose |
|-------|-----------|--------|
| `bad_channels_basic` | `FlatChannel`, `ChannelCorr` | Identify flat or spatially uncorrelated channels |
| `huge_amplitude_abs` | `Amplitude` (absolute threshold 1 mV) | Catch saturations and amplifier clip artefacts |
| `huge_artifacts` | `Amplitude` (4 IQR outliers per channel) + `MaxChange` (4 IQR outliers, 500 ms window) | Detect large-amplitude transients and rapid-change events |

Post-detection modifiers (`ShortBadSegments`, `ShortGoodSegments`, `Mask`) clean up and extend the resulting rejection mask. Bad channels are added to `raw.info['bads']` so the ICA fitting step can exclude them.

**ICA fitting**

The working copy is high-pass filtered at **1 Hz** (default `l_freq_ica=1`) to remove slow drifts that can destabilise the ICA decomposition, while keeping frequencies relevant for identifying ocular and cardiac components. ICA is then fitted on this copy with `reject_by_annotation=True` so that all bad segments flagged in the detection pass above are excluded from the covariance estimate. The number of components is set automatically (`n_components='auto'`) using the rule $n \leq \sqrt{m/30}$ where $m$ is the number of clean samples and $n$ is the number of channels.

**Component labelling**

Components are labelled using [mne-icalabel](https://mne.tools/mne-icalabel) (ICLabel, default) or correlation-based detectors (`find_bads_eog` / `find_bads_ecg`). Components classified as eye blink, muscle artifact, heart beat, or line noise above a probability threshold (`iclabel_lim_probability=0.9`) are selected for removal.

**Application to original data**

The selected artifact components are subtracted from a **copy of the original (unfiltered) data** — not from the 1 Hz filtered copy. The subtraction is performed by reconstructing only the artifact components and subtracting them from the raw signal (`raw._data -= artifact_components._data`). This preserves the broadband characteristics of the data.

**Important:** the artifact detection performed on the working copy before ICA is used only to guide the ICA fit and is **not transferred** to the output. The output `raw_clean` is a clean copy of the original data with no APICE artifact matrices. Artifact detection starts fresh in the subsequent APICE default pipeline.

---

#### 1.4 Artifact Correction

APICE implements three correction methods that repair artifacts in the data, reducing the amount that must ultimately be rejected.

---

##### Target PCA

**What it corrects:** Short-duration transient artifacts (default max 100 ms) where a large-amplitude component is shared across multiple channels — electrode pops, amplifier resets, brief EMG bursts.

**How it works:** For each bad segment identified in BCT, PCA is applied to the selected channels over the affected time window. The leading components — which capture most variance and represent the common artifact — are removed, and the remaining components are back-projected to reconstruct a corrected signal. The number of components removed can be fixed or determined by a cumulative variance threshold (`variance_to_remove`, default 0.98). A splice step then realigns each corrected segment with the surrounding data (`splice_method`). The default, `1` (as in the MATLAB APICE), shifts every following segment to start at the previous sample: this removes "step" artifacts (a permanent jump of the baseline where only the jump is marked), but the offsets accumulate in the good data and are removed by a later high-pass. `'trend'` changes only the corrected samples: their linear trend is replaced by a robust trend fitted to ~1 s of good data on each side (skipping ~20 ms, within the epoch, excluding bad and corrected samples); a step is then left in the data. `'trend'` is not recommended for infant data: with large slow waves it removes real activity inside the segments. `'adaptive'` decides per segment: the difference between the mean of the good data after and before it is computed with the longest window (4 s, 2 s or 1 s) that fits in the contiguous good data on both sides, and compared with a matched reference: the same difference (same window, same gap) at all positions of contiguous good data of the same channel; with less than 1 s of clean data on either side it is undecidable. If the difference exceeds `splice_step_k` (default 2.5) robust SDs of the reference it is a step and the data after it are shifted; the corrected samples are then aligned at their edges keeping their own shape (offset at the start, linear ramp to the end, as the MATLAB method 3), so good data change only after detected steps. Segments without enough good data to decide are spliced as method 1 (`splice_undecidable='method1'`, default) or only at their edges (`'edges'`). The numbers of steps, segments without step and undecidable segments are printed in the log and reported in the preprocessing summary (`n_splice_steps`, `n_splice_no_step`, `n_splice_undecidable`). With method `1` and `'adaptive'`, segments longer than `splice_max_gap` (default 1 s; `None`: no limit) never shift the data after them: they are only aligned at both edges, keeping their own shape. A level difference across a long artifact is mostly slow activity, which the high-pass applied after each correction removes, whereas a step artifact is a brief jump; shifting all later data there would add nothing. These are counted as `n_splice_long`. In an ERP comparison on six 5-month-old recordings (2026-11), method 1 and the `'adaptive'` variants gave SMEs within about 2.5% of each other; method 1 remains the default.

After correction and splicing, the correction removes the drifts the splicing may leave (its `baseline` setting; default `{"method": "highpass", "l_freq": "data"}`, a high-pass of the continuous data at the data's own high-pass; `null`: none). It runs only if something was corrected, and not on epochs. With `"data"` the cutoff is `raw.info['highpass']`, read when the correction runs, so the drift correction follows the filter already applied to the data: in `preprocess_apice_default` this is the function's `l_freq`, or a higher high-pass applied before APICE (e.g. 0.5 Hz). The frequency used is printed in a framed message, and the history and the report show it as e.g. `high-pass 0.5 Hz (from data)`. If `raw.info['highpass']` is 0 (data not high-pass filtered) or not a valid frequency, the correction stops with an error before correcting anything, asking to set `baseline.l_freq` in Hz (or to high-pass the data first). The recording is filtered a second time at the same cutoff: the passband is unchanged and the attenuation at the cutoff goes from -6 dB to -12 dB. `info['highpass']` may also be a value written by the reader (a hardware filter), which `"data"` then follows. `baseline.l_freq` can also be a frequency in Hz. It should be the high-pass already applied to the data: a lower one leaves the drifts the splicing introduces between the two frequencies (e.g. data high-passed at 0.5 Hz, drift correction at 0.1 Hz), a higher one filters the whole recording more than intended. When the data are high-pass filtered (`raw.info['highpass']` > 0) at a different frequency, the correction warns (`DriftCorrectionFilterWarning`, a `RuntimeWarning`) with both values.

---

##### Segment-wise Spline Interpolation

**What it corrects:** Longer bad channel-time segments (BCT entries) where the artifact is spatially localised — affecting only a minority of channels at a given time. Rather than rejecting the entire time window, the affected channels are repaired by interpolation from their good neighbours.

**How it works:** For each contiguous bad segment, the correction checks whether the proportion of bad channels is below a threshold (`p`, default 0.5). If so, each affected channel is reconstructed using **spherical spline interpolation** (Perrin et al. method): the signal is estimated from nearby good-quality electrodes weighted by an inverse-distance spline on the scalp sphere. A splice step then realigns each corrected segment with the surrounding data (`splice_method`). The default, `1` (as in the MATLAB APICE, but per channel), shifts every following segment of a channel to start at its previous sample, at the boundaries where that channel was interpolated: this removes "step" artifacts (a permanent jump of the baseline where only the jump is marked), but the offsets accumulate in that channel's good data and are removed by a later high-pass. Channels not interpolated at a boundary are not changed. The original method 1 shifted every channel at every boundary (segments are cut wherever the set of bad channels changes), adding offsets to good channels; that behaviour was removed after validation (see 1.6). `'trend'` changes only the corrected samples: their linear trend is replaced by a robust trend fitted to ~1 s of good data on each side (skipping ~20 ms, within the epoch, excluding bad and corrected samples); a step is then left in the data. `'trend'` is not recommended for infant data: with large slow waves it removes real activity inside the segments. `'adaptive'` decides per segment: the difference between the mean of the good data after and before it is computed with the longest window (4 s, 2 s or 1 s) that fits in the contiguous good data on both sides, and compared with a matched reference: the same difference (same window, same gap) at all positions of contiguous good data of the same channel; with less than 1 s of clean data on either side it is undecidable. If the difference exceeds `splice_step_k` (default 2.5) robust SDs of the reference it is a step and the data after it are shifted; the corrected samples are then aligned at their edges keeping their own shape (offset at the start, linear ramp to the end, as the MATLAB method 3), so good data change only after detected steps. Segments without enough good data to decide are spliced as method 1 (`splice_undecidable='method1'`, default) or only at their edges (`'edges'`). The numbers of steps, segments without step and undecidable segments are printed in the log and reported in the preprocessing summary (`n_splice_steps`, `n_splice_no_step`, `n_splice_undecidable`). With method `1` and `'adaptive'`, segments longer than `splice_max_gap` (default 1 s; `None`: no limit) never shift the data after them: they are only aligned at both edges, keeping their own shape. A level difference across a long artifact is mostly slow activity, which the high-pass applied after each correction removes, whereas a step artifact is a brief jump; shifting all later data there would add nothing. These are counted as `n_splice_long`. In an ERP comparison on six 5-month-old recordings (2026-11), method 1 and the `'adaptive'` variants gave SMEs within about 2.5% of each other; method 1 remains the default.

This is the most effective correction for localised artifacts confined to a few electrodes per time window (e.g., sweat, single-electrode movement). After correction and splicing, the drifts are removed as part of the correction (`baseline` setting, as for Target PCA above).

---

##### Channel-wise Spline Interpolation

**What it corrects:** Channels that are globally bad throughout the recording (in BC) and cannot be recovered by segment-wise correction because the artifact is persistent.

**How it works:** For each BC channel, the entire time series is replaced with a spherical spline reconstruction from the surrounding good channels, subject to the same proportional constraints on bad neighbours. Conceptually equivalent to MNE's standard interpolation, but operating on the APICE artifact matrices and parallelised across channels.

---

#### 1.5 Default Preprocessing Sequence

`run_preprocessing` orchestrates three phases. The table below shows the full default step sequence:

**Phase 1 — Initial steps** (`preprocess_initial_steps`)

| # | Step | Notes |
|---|------|-------|
| 1 | Drop / pick channels (optional) | Remove or subset channels |
| 2 | Crop / resample (optional) | Time-domain trimming or resampling |
| 3 | Stim channels → annotations (optional) | Events transferred to annotation track |
| 4 | Set montage (optional) | Electrode positions required for spline interpolation |
| 5 | High-pass filter (0.1 Hz) | Removes slow drifts |
| 6 | ZapLine 50 Hz (default) | Removes line noise |

**Phase 2 — ICA** (`clean_ica`, only when `apply_ica=True`)

| # | Step | Notes |
|---|------|-------|
| 7 | Detect flat channels + channel correlation + huge amplitude artifacts on a working copy | `FlatChannel`, `ChannelCorr`, `Amplitude`, `MaxChange` (500 ms); bad data annotated on copy |
| 8 | Filter working copy to 1 Hz HP | Stabilises the ICA decomposition |
| 9 | Fit ICA excluding annotated bad segments | `n_components` set automatically; Picard algorithm by default |
| 10 | Label artifact components (ICLabel / correlation) | Eye blink, muscle, cardiac, line noise |
| 11 | Subtract artifact components from **original data** | Pre-ICA detection is **not kept** — output has no artifact matrices |

**Phase 3 — APICE default pipeline** (`preprocess_apice_default`)

| # | Step | Notes |
|---|------|-------|
| 12 | High-pass filter (0.1 Hz) | Re-applied to ICA-cleaned data |
| 13 | ZapLine (optional) | Configured separately from Phase 1 |
| 14 | Low-pass filter (40 Hz) | Removes high-frequency content |
| 15 | Initialise artifact structures | BCT / BC / BT / CCT matrices created; reference channels declared (never marked bad nor interpolated while flat, see Reference Channels) |
| 16 | **Detect bad channels** | Flags globally broken/noisy channels (BC) |
| 17 | **Detect glitches** | BCT updated with transient spikes and pops |
| 18 | **Correct glitches — Target PCA** | Short artifact segments removed; drift correction (high-pass) as part of the correction |
| 19 | **Detect artifacts** | BCT updated with motion, muscle, and other artifacts |
| 20 | **Correct segments — Segment-wise spline** | Localised bad segments repaired; drift correction (high-pass) as part of the correction |
| 21 | **Correct channels — Channel-wise spline** | Globally bad channels interpolated |
| 22 | **Re-detect artifacts** | Final sweep to flag remaining bad data after correction |
| 23 | Export | `.fif`, HTML report, summary CSV, JSON configs |

#### 1.6 Differences from the Original APICE (MATLAB)

The default pipeline follows the MATLAB APICE (Fló et al. 2022) step by step. Bug fixes that bring the Python code back in line with the MATLAB behaviour are not listed here. The differences in **default** behaviour are:

| Change | Original APICE | APICE-Py default | Configuration |
|---|---|---|---|
| Splicing after long corrected segments | Method 1 shifts the data after every corrected segment so that they start where the segment ends; the offsets accumulate and are removed by the following high-pass. | Same for segments up to 1 s. Segments longer than 1 s do not shift the data after them: the segment's start is aligned to the data before it and its end is ramped linearly to meet the data after it, which keep their level. A level difference across a long artifact is mostly slow activity, removed by the high-pass, whereas a step artifact is a brief jump. Counted as `n_splice_long`. | `splice_max_gap` (default 1 s; `None`: no limit, as in the original) in the Target PCA and segment-wise spline configs |
| Method 1 splicing in the segment-wise spline correction (bug fix) | The segments are cut wherever the set of bad channels changes (kept in APICE-Py), and at every segment boundary method 1 shifts **all** channels that are good before it, including channels that were not interpolated there. These shifts (each one sample-to-sample difference) accumulate as a random walk in good data; after the high-pass they still produced most of the new false alarms of the final detection (development data, 2026-11: 0.20 % of samples on real data, 0.72 % with added artifacts). | Each channel is aligned only at the boundaries where it was interpolated just before or just after; channels not interpolated are not changed. New false alarms: 0.017 % and 0.012 %; clean data and step correction unchanged. Target PCA is not affected (it already splices one channel at a time). | `splice_method=1` (default). The original behaviour (former `splice_method='1_legacy_buggy'`) was removed after validation. |
| Thresholds after correction | The final artifact detection (step 22) recomputes all relative thresholds on the corrected data. | The relative thresholds (Q1/Q3 ± k·IQR, per channel or pooled) set by the artifact detection before correction (step 19, its last loop when loops are used) are stored per detector and channel and reused in step 22. Recomputing them on cleaner data lowers them (by about 3–7 % in the development data) and adds false alarms. Where no stored limit matches (other detector parameters, a channel without a limit), it is recomputed with a warning. The limits are saved in the sidecar file. | `thresholds_after_correction='reuse'` (default) in `preprocess_apice_default` / `run_preprocessing`; `'recompute'` restores the original behaviour. Per detection step: `thresholds='record' \| 'reuse' \| 'recompute'` (see `apice/thresholds.py`) |

Options added in APICE-Py that are **not** the default (e.g. `splice_method='adaptive'` or `'trend'`, `splice_undecidable`) are described in the corresponding sections and do not change the default pipeline.

---

#### 1.7 Recording Boundaries

A recording can contain discontinuities: files joined with `mne.concatenate_raws`, parts removed in EEGLAB, or a BrainVision recording paused and restarted. The data on the two sides of such a boundary are unrelated, so a jump at the boundary is not an artifact, and no computation should mix samples across it.

**How boundaries are read.** MNE marks a join with a zero-duration `BAD boundary` + `EDGE boundary` pair; EEGLAB files read with `read_raw_eeglab` only have `boundary`, and BrainVision files `New Segment/...`. At the start of `preprocess_initial_steps` and `preprocess_apice_default` (option `boundaries`, also in `run_preprocessing`), every annotation matching one of the patterns in `apice.boundaries.BOUNDARY_PATTERNS` (`boundary`, `bad boundary`, `edge boundary`, `new segment*`; case-insensitive, `fnmatch` patterns) gets the MNE pair at its onset (`normalize_boundaries`). MNE's own tools then respect it too (`raw.filter`, ICA, `Epochs(reject_by_annotation=True)`). `boundaries=None` ignores boundaries; a list of strings sets other patterns. The parts are always derived from the annotations (`get_segments`, `ArtifactsRaw.breaks`), never stored in the sidecar.

**What runs per part.**

| Step | Per part | Over the whole recording |
|---|---|---|
| Filtering (`Filter`, also the drift correction after each correction) | each part filtered separately (`skip_by_annotation=('edge', 'bad_acq_skip')`), edges padded by repeating the edge sample (`pad='edge'`, as EEGLAB `firfilt`; MNE's default reflection inflated slow drifts at the ends of parts, which were then marked) | |
| ZapLine | 30 s chunks laid out within each part; parts shorter than 1 s are left out | line-frequency detection |
| Resampling (`resample_by_segment`) | each part resampled separately (as EEGLAB `pop_resample`) | |
| Detection features | every detector computes its features on each part (windows never cross a boundary). Parts shorter than half a detector's window (`MIN_WINDOW_FRACTION`) are not computed there and get no marks | relative thresholds, z-scores |
| Mask post-processing (masking, short bad / short good segments, BC / BT derivation) | runs are split at boundaries; masking never spreads into the next part | |
| Target PCA | bad runs searched and masked per part; splicing per part | channel normalisation and the PCA |
| Segment-wise spline | interpolation blocks restart at each part; intervals cut at boundaries; splicing per part | |
| Epoching (`segment`, `compute_epochs_and_evoked`) | epochs spanning a boundary are dropped (drop-log reason `"boundary"`) | |

Channel-wise spline interpolation is instantaneous and needs no change. `BAD_ACQ_SKIP` spans are left out of filtering, as in MNE. Resampling does not rely on `raw.resample` alone because MNE splits it only at the pieces joined by `concatenate_raws` in the current session, not at annotations (EEGLAB `boundary`, or a concatenated file saved and read again).

**Checks on real data** (2026-12-03; ds002718 sub-002, six runs joined by EEGLAB `boundary` events, MNE 1.13):

- *Padding at the edges of each part* (0.1 Hz high-pass + 40 Hz low-pass per part; RMS over channels in the last / first 2 s of each run; mid-run 28.4 µV):

  | Padding | Last 2 s | First 2 s |
  |---|---|---|
  | `reflect_limited` (MNE default) | 37.6 µV | 22.8 µV |
  | `edge` (APICE-Py, as EEGLAB `firfilt`) | 29.4 µV | 19.6 µV |
  | `symmetric` | 26.5 µV | 19.8 µV |
  | filtering across boundaries | 30.2 µV | 21.1 µV |

  With `reflect_limited`, the detection then marked 8.6 % bad times within ±2 s of the boundaries (3.3 % when filtering across them); with `edge`, 3.2 %.
- *Full preprocessing* (initial steps 0.1–100 Hz + ZapLine 50 Hz, then `preprocess_apice_default`) with `boundaries='auto'` vs `None`: the same bad channels; bad times elsewhere 0.6 % in both. Within ±2 s of the 5 boundaries:

  | | `'auto'` | `None` |
  |---|---|---|
  | Bad times | 0 % | 3.2 % |
  | Bad channel-time (good channels) | 0.9 % | 5.6 % |
  | Corrected channel-time | 11.2 % | 10.2 % |
  | RMS last / first 2 s of each run (mid-run 20.6 µV) | 22.1 / 18.5 µV | 43.1 / 42.7 µV |

  With `None` the filters spread each jump between runs over the neighbouring seconds, which are then marked; with `'auto'` the jump stays a one-sample step. Data more than 30 s from any boundary also differ between the two runs (RMS 8 µV, data 23 µV). This is not an effect of the boundaries themselves: the bad-channel detection uses 10 s windows every 5 s, and with `'auto'` each run starts its own window grid; the runs here start at 491, 988, 1493, 1986 and 2491 s, which are not multiples of 5 s, so from the second run on every window covers slightly different data. The masks then differ in 0.2–0.5 % of the samples, and the corrections built on them differ (Target PCA, then the segment-wise spline, which accounts for most of the difference). The first run, whose grid is the same in both modes, differs by only 0.1 µV (median). Running `None` on the same recording started 2 s later (grid shifted, no boundaries) gives the same difference (7.6 vs 7.7 µV RMS of 1 s means), so this is how much APICE's output depends on where its detection windows fall, not something added by the boundary handling.

---

### 2. Segmentation Pipeline

The segmentation pipeline converts preprocessed data (a Raw and its `ArtifactsRaw`, read with `read_raw_apice`) into epochs, identifies bad epochs, and computes evoked responses. Entry points are `run_segmentation` (batch) and `segment_default_pipeline` / `compute_epochs_and_evoked` (single file). Epochs are cut with `reject_by_annotation=False`, so epochs overlapping bad times are kept and marked; they are rejected by the bad-epoch criteria (2.4), which records the reason.

---

#### 2.1 Epoching and Artifact Transfer

Events are extracted from MNE annotations using `mne.events_from_annotations`. The raw data is then cut into epochs around each event. During segmentation, the raw-level artifact matrices (BCT, BC, BT) are transferred to the corresponding time windows of the epoch-level matrices so that no prior rejection information is lost.

---

#### 2.2 Epoch-level BC/BT Derivation

After transfer, `define_bcbt` is applied **per epoch independently** using the same fixed-point algorithm. This means that a channel that was globally bad in the raw recording will be BC in every epoch, but a channel that was transiently bad in only a subset of epochs will be BC only in those epochs — enabling more granular data recovery. Thresholds are set via `cfg_define_bcbt_epochs`.

---

#### 2.3 Per-epoch Channel Interpolation

For each epoch, channels flagged as BC in that epoch (but not necessarily across all epochs) are candidates for spherical spline interpolation from good neighbours. This allows recovery of epochs where only a few channels are locally bad — preserving the epoch rather than rejecting it outright. The same proportional constraints as the channel-wise spline apply.

After interpolation, BC/BT are re-derived to reflect the corrected data.

---

#### 2.4 Bad Epoch Definition

An epoch is flagged as bad (BE) if it fails **any** of the following criteria:

| Criterion | Parameter | Default | What is checked |
|-----------|-----------|---------|-----------------|
| Artifact ratio | `bad_data` | 1.0 | Fraction of BCT entries that are True in the epoch |
| Bad-time ratio | `bad_time` | 0 | Fraction of BT time points in the epoch |
| Bad-channel ratio | `bad_channel` | 0.3 | Fraction of BC channels in the epoch |
| Distance to evoked | `lim_dist` | 2.0 | Distance of the epoch's ERP from the average ERP (z-score units); flags epochs with an unusual topography |
| Global Field Power | `lim_gfp` | 2.0 | Z-score of the epoch's mean GFP relative to all epochs; flags epochs with abnormally large responses |

The first three criteria operate on artifact masks alone. The distance and GFP criteria operate on the EEG signal itself and can catch epochs that look clean by mask criteria but contain unusual waveforms (e.g., sporadic high-amplitude responses not captured by detection).
The rejection reason(s) for each epoch are stored as a list in the attribute `rejection_reasons` in the artifacts structure.

---

#### 2.5 Evoked Response Computation

Evoked responses are computed from epochs not flagged as bad (BE = False). The `evoked_by` parameter controls grouping:

- `"all"` — one grand-average across all good epochs.
- A list of event labels — separate averages per event type.
- `None` — skip evoked computation.

---

## Part B — Technical Reference

---

### 3. Data Structures

APICE keeps its artifact masks **next to** plain MNE objects (`mne.io.Raw`,
`mne.Epochs`), in an `ArtifactsRaw` / `ArtifactsEpochs` object (section 4),
and copies the essential marks into the MNE object so that MNE functions and
other toolboxes see them.

#### Plain MNE objects + Artifacts

```python
import mne
from apice.artifacts_structure import ArtifactsRaw
from apice.steps import read_raw_apice, save_raw_apice, save_epochs_apice

raw = mne.io.read_raw_fif("sub-01_raw.fif", preload=True)
art = ArtifactsRaw.from_raw(raw)             # or: raw, art = read_raw_apice(fname)
art.detect_bad_channels(raw)
art.detect_glitches(raw)
art.correct_target_pca(raw)
art.detect_artifacts(raw)
art.correct_spline_segments(raw)
art.correct_spline_channels(raw)
save_raw_apice(raw, art, "sub-01-preproc-raw.fif")

epochs, eart = art.segment(raw, events, event_id, tmin=-0.2, tmax=0.8, baseline=None)
eart.correct_spline_channels(epochs)
eart.define_bad_epochs(epochs)
eart.remove_bad_epochs(epochs)
save_epochs_apice(epochs, eart, "sub-01-epo.fif")
```

Each method realigns the masks to the MNE object (if it was changed with MNE:
channels picked / dropped / reordered / added, crop, resample, epochs
selected or dropped; an `AlignmentError` is raised when that is not
possible), reads back the user's changes to APICE's marks, runs, re-derives
BC / BT and exports the marks; it changes the MNE object in place (`segment`
returns new epochs and their artifacts). The same steps exist as functions in
`apice.steps` (`step(inst, artifacts, ...)`).

**What the MNE object carries:**

| Mark | Continuous data | Epochs |
|------|-----------------|--------|
| Bad channels (BC) | `info['bads']` | `info['bads']` (channels bad in every epoch, and manual bad channels) |
| Bad times (BT) | `BAD_apice` annotations, `extras={'apice': True}` (MNE skips them when epoching with `reject_by_annotation=True`, filtering and fitting ICA) | — |
| Bad epochs (BE) and reasons | — | `metadata` columns `apice_bad`, `apice_reasons` |
| BCT, CCT, per-epoch BC, BT of epochs, provenance layers, history | sidecar file | sidecar file |

**Sidecar file** `<name>-apice.npz` next to `<name>.fif` (e.g.
`sub-01-preproc-raw-apice.npz`, `sub-01-epo-apice.npz`): all masks, the
provenance layers, rejection reasons, parameters and the processing history
(step, configuration, APICE version, time). `read_raw_apice` /
`read_epochs_apice` read it with the `.fif`; without it the artifacts are
rebuilt from `info['bads']`, the `BAD_apice` annotations and the epochs
metadata, with a warning that the channel-level masks are lost. Files written
by the former `RawAPICE.export` / `EpochsAPICE.export` are not read.

**User changes between steps** (checked against what APICE exported last):

| Change in the MNE object | Effect |
|---|---|
| `BAD_apice` annotation deleted or shortened | those samples are good (`BTgood`) |
| channel removed from `info['bads']` | good (`BCgood`), or no longer a manual bad channel |
| channel added to `info['bads']` | manual bad channel (`BCmanual`) |
| `apice_bad` switched in the epochs metadata | epoch good (`BEgood`) or bad with reason `manual` (`BEmanual`) |
| epoch marked / unmarked in `eart.plot(epochs)` | same as switching `apice_bad` (see below) |
| other annotations | ignored, unless incorporated: `art.incorporate_annotations(raw, pattern, source='manual', remove=False)` adds the annotations matching `pattern` to BCT (whole-channel ones on all channels), optionally removing them |

The user's decisions survive the re-derivation of BC / BT and re-running the
bad-epoch criteria.

**Reviewing bad epochs in the browser.** `epochs.plot()` alone does not show
APICE's bad epochs (they stay in the data, flagged in `apice_bad`), and on
close MNE drops the epochs clicked in it (`'USER'` in `drop_log`), so APICE
would only see them disappear. `eart.plot(epochs)` instead opens the MNE
browser on a copy, with APICE's bad epochs already marked (red) and the
channels bad in only some epochs in orange (`bad_channel_color`). On close
the changes are read back: an epoch marked in the browser becomes bad with
the reason `manual` (`BEmanual`), an APICE bad epoch unmarked becomes good
(`BEgood`), and channels marked or unmarked become manual bad (`BCmanual`) or
good (`BCgood`); `fig.apice_changes` lists them. `epochs` keeps all its epochs
(they are removed later by `remove_bad_epochs`). With `block=True` (default)
the call returns once the browser is closed; with `block=False` (notebooks)
the changes are applied when it is closed. Pre-marking uses internals of the
MNE browser (`fig.mne.bad_epochs`, and the colour table of the Qt browser);
if a future MNE version lacks them, APICE's bad epochs are shown in grey and
a click switches an epoch's state (with a warning).

**Methods of `ArtifactsRaw`** (taking the Raw): `from_raw` (with `reference_channels`, see 1.2 Reference Channels),
`detect_bad_channels`, `detect_glitches`, `detect_artifacts`,
`correct_target_pca`, `correct_spline_segments`, `correct_spline_channels`,
`segment`, `incorporate_annotations`,
`align_to`, `export_to`, `sync_from`, `save`,
`plot_percentage_of_bad_data_across_sensors`; and, on the masks only,
`define_bcbt`, `plot_artifact_structure`, `plot_bad_channels_bar`,
`plot_bad_times_line`, `print_summary`.

**Methods of `ArtifactsEpochs`** (taking the Epochs): `from_epochs`,
`detect_*`, `correct_*`, `normalize`,
`define_bad_epochs`, `define_bad_epochs_artifacts` / `_dist` / `_gfp` /
`_manual`, `remove_bad_epochs`, `bad_epochs`, `align_to`, `export_to`,
`sync_from`, `save`, `plot` (browser with bad epochs marked, see above),
`plot_percentage_of_bad_data_across_sensors`,
`plot_rejection_summary`; and the mask-only methods as above.

The pipeline (`run_preprocessing`, `preprocess_apice_default`,
`run_segmentation`, `segment_default_pipeline`, `compute_epochs_and_evoked`)
uses these objects and returns them as pairs: `raw, artifacts, summary,
report` and `epochs, artifacts, evokeds, summary, report`.

#### Former classes RawAPICE / EpochsAPICE

`RawAPICE` and `EpochsAPICE` (subclasses of `mne.io.RawArray` /
`mne.EpochsArray` holding the artifacts as an attribute) and the loaders
`load_rawapice` / `load_epochapice` were removed in the 2026-11 revision.
Their methods map as follows:

| Former | Now |
|--------|-----|
| `RawAPICE(raw, **params)` | `ArtifactsRaw.from_raw(raw, **params)` (the Raw stays a plain MNE object) |
| `raw.detect_*(cfg)`, `raw.correct_*(cfg)` | `art.detect_*(raw, cfg)`, `art.correct_*(raw, cfg)` |
| `raw.segment_continuous_data(events, event_id, epoching_kwargs)` | `epochs, eart = art.segment(raw, events, event_id, **epoching_kwargs)` |
| `epochs.define_bad_epochs*(...)`, `epochs.remove_bad_epochs()`, `epochs.normalize()` | `eart.define_bad_epochs*(epochs, ...)`, `eart.remove_bad_epochs(epochs)`, `eart.normalize(epochs)` |
| `crop`, `pick`, `resample`, `drop`, epoch selection keeping the masks in step | plain MNE methods; `align_to` realigns the masks at the next APICE call |
| `export`, `load_rawapice`, `load_epochapice` | `save_raw_apice` / `read_raw_apice`, `save_epochs_apice` / `read_epochs_apice` (files written by the former export are not read) |
| `plot_*` | the same methods of `ArtifactsRaw` / `ArtifactsEpochs` (`plot_percentage_of_bad_data_across_sensors` takes the MNE object) |

---

### 4. Artifact Structure Classes

The `Artifacts` base class (in `apice/artifacts_structure.py`) initialises and holds the rejection matrices. Two concrete subclasses cover the two data types:

| Class | Attached to | Extra attributes |
|-------|-------------|-----------------|
| `ArtifactsRaw` | a plain `mne.io.Raw` | BCT `(n_ch, n_s)`, BC `(n_ch, 1)`, BT `(1, n_s)`, CCT `(n_ch, n_s)`; layers `BCmanual`, `BCgood`, `BTgood`, `incorporated`; `history` |
| `ArtifactsEpochs` | plain `mne.Epochs` | BCT, BC, BT, CCT per epoch + BE `(n_ep,)`, `rejection_reasons` (list of sets per epoch); layers `BCmanual`, `BCgood`, `BEmanual`, `BEgood`; `selection`; `history` |

Common methods: `update_bc`, `update_bt`, `set_bc`, `set_bt`, `reset_bc`, `reset_bt`, `include_short_bad_segments`, `reject_short_good_segments`, `mask_bad_segments`, `define_bcbt`, `print_summary`.

**BC/BT derivation algorithm** (selected at initialisation via `bcbt_method`):

| Value | Algorithm | Description |
|-------|-----------|-------------|
| `'functional'` *(default)* | `define_bcbt_functional` | Single threshold, fixed-point iteration, convergence guaranteed |
| `'fix'` | `define_bcbt_fix` | Multi-cycle with progressively stricter thresholds (legacy) |

---

### 5. Detection Algorithm Classes

All detection algorithms are in `apice/artifacts_detection.py` and inherit from `DetectionMethod`.

**`DetectionMethod` interface:**

| Method | Called by | Description |
|--------|-----------|-------------|
| `compute(raw)` | `run_algorithms` (once per group) | Computes and caches the feature matrix |
| `reject(raw)` | `run_algorithms` (each loop iteration) | Applies threshold; returns `(raw, bct)` |

**Detection classes:**

| Class | Feature | Threshold |
|-------|---------|-----------|
| `Amplitude` | Raw EEG amplitude | Absolute or IQR-relative per channel |
| `RunningAverage` | Fast running average; fast − slow difference | Two independent IQR-relative thresholds |
| `TimeVariance` | Rolling-window variance | Upper IQR-relative threshold per channel |
| `MaxChange` | Max sample-to-sample difference in sliding windows | Upper IQR-relative threshold (cube-root transformed) |
| `CrossElectrodesOutlier` | Z-scored amplitude across channels in sliding windows | Absolute threshold on z-score (mandatory z-scoring) |
| `Power` | Mean spectral power in a specified frequency band in sliding windows | Upper IQR-relative threshold per channel |
| `ChannelCorr` | Mean top-*k* correlation with spatial neighbours in sliding windows | Lower absolute threshold (low correlation = bad) |
| `FlatChannel` | Proportion of near-zero-change samples in sliding windows | Upper absolute threshold (high flat-proportion = bad) |

**Post-detection modifiers (`ModifyRejection` subclasses):**

| Class | Purpose |
|-------|---------|
| `Mask` | Extends each bad segment by a temporal buffer |
| `ShortGoodSegments` | Marks short good intervals flanked by bad data as bad |
| `ShortBadSegments` | Removes bad segments shorter than a minimum duration |

---

### 6. Configuration and Execution

#### ArtifactsConfiguration

`ArtifactsConfiguration` (in `apice/artifacts_rejection.py`) builds and validates detection pipeline configurations as a nested dictionary that round-trips to/from JSON.

```python
from apice.artifacts_rejection import ArtifactsConfiguration

cfg = ArtifactsConfiguration()

cfg.add_algorithm_group("glitches", min_loops=1, max_loops=3,
                        min_rejection=0.01, define_bcbt=True)
cfg.add_algorithm("glitches", "MaxChange",
                  {"thresh": [None, 2.0], "time_window": 0.1})
cfg.add_algorithm("glitches", "ShortBadSegments",
                  {"min_bad_time": 0.05}, post_detection=True)

cfg.save_to_json("my_glitch_config.json")
```

**Key methods:**

| Method | Description |
|--------|-------------|
| `add_algorithm_group(name, min_loops, max_loops, min_rejection, position, define_bcbt)` | Add a named algorithm group |
| `add_algorithm(add_to, class_name, parameters, position, algorithm_name, post_detection)` | Add an algorithm to a group |
| `save_to_json(path)` | Serialise configuration to JSON |
| `load_from_json(path)` | Load configuration from JSON |
| `check_configuration()` | Validate class names and parameter signatures |
| `concatenate_configurations(list_of_cfgs)` | Merge multiple configuration objects |

Ready-made configuration builders for standard use cases are in `apice/standard_conf.py` (e.g., `cfg_detect_bad_channels()`, `cfg_detect_artifacts_motion()`). The script `script_create_custom_configuration.py` demonstrates how to build and export custom configurations.

Default configurations shipped with the package live in `apice/default_cfg/`.

---

#### JSON Configuration Schema

```json
{
  "group_name": {
    "position": 1,
    "min_loops": 1,
    "max_loops": 3,
    "min_rejection": 0.01,
    "define_bcbt": true,
    "algorithms": {
      "algorithm_label": {
        "position": 1,
        "class_name": "MaxChange",
        "post_detection": false,
        "parameters": {
          "thresh": [null, 2.0],
          "time_window": 0.1
        }
      }
    }
  }
}
```

**Group-level fields:** `position` (execution order among groups), `min_loops`, `max_loops`, `min_rejection`, `define_bcbt`.

**Algorithm-level fields:** `position` (order within the group), `class_name` (must match a class in `apice.artifacts_detection`), `post_detection` (bool), `parameters` (constructor keyword arguments for that class).

---

#### run_algorithms Execution Flow

```
run_algorithms(raw, cfg)
│
├─ Load and validate configuration
│
└─ For each group (sorted by position):
    │
    ├─ [Compute phase]  for each detection algorithm:
    │      algorithm.compute(raw)           ← runs once per group
    │
    ├─ [Rejection loop]  for loop = 1 … max_loops:
    │      bct_new = all-False
    │      for each detection algorithm:
    │          raw, bct = algorithm.reject(raw)
    │          bct_new |= bct
    │      new_rejection% = (bct_new AND NOT BCT).sum() / BCT.size
    │      if new_rejection% < min_rejection AND loop > min_loops:
    │          break   ← discard this loop's results, do not update BCT
    │      raw.artifacts.BCT |= bct_new
    │
    ├─ [Post-detection]  for each post_detection algorithm:
    │      raw, bct = algorithm.reject(raw)
    │
    └─ if define_bcbt:
           raw.artifacts.define_bcbt()     ← update BC and BT from BCT
```

---

### 7. Artifact Correction Classes

All correction classes are in `apice/artifacts_correction.py` and inherit from `ArtCorrection`, which manages parameter loading, logging, and bookkeeping of corrected samples (CCT update).

| Class | Corrects | Key parameters |
|-------|---------|----------------|
| `TargetPCA` | Short transient segments via PCA component removal | `max_time` (max segment duration, default 0.1 s), `variance_to_remove` (default 0.98), `splice_method` |
| `SegmentSphericalSplineInterpolation` | BCT segments where a minority of channels are bad | `p` (max bad-channel proportion, default 0.5), `min_intertime` (min bad-segment duration), `parallelize_mode` (`'auto'`, `'channels'`, `'segments'`) |
| `ChannelsSphericalSplineInterpolation` | Globally bad channels (BC) for the whole recording or per epoch | `p` (max bad-channel proportion, default 0.3), `p_neighbors` (max bad-neighbour proportion, default 1) |

Correction classes are invoked through `ArtifactsRaw.correct_target_pca(raw, cfg)`, `correct_spline_segments(raw, cfg)`, `correct_spline_channels(raw, cfg)` and `ArtifactsEpochs.correct_spline_channels(epochs, cfg)`, which load parameters from JSON configuration files.

---

### 8. IO Functions

All IO utilities are in `apice/io.py`.

**Loading data back into APICE objects:**

| Function | Purpose |
|----------|---------|
| `apice.steps.read_raw_apice(fname)` | Read a `.fif` and its sidecar; returns `(raw, ArtifactsRaw)` |
| `apice.steps.save_raw_apice(raw, art, fname)` | Export the marks to the Raw, save the `.fif` and the sidecar |
| `apice.steps.read_epochs_apice(fname)` | Read an epochs `.fif` and its sidecar; returns `(epochs, ArtifactsEpochs)` |
| `apice.steps.save_epochs_apice(epochs, eart, fname)` | Export the marks to the epochs, save the `.fif` and the sidecar |

**Discovering files to process:**

| Function | Purpose |
|----------|---------|
| `get_files_to_process(input_dir, output_dir, data_selection_method, processed_file_pattern)` | Return raw files from a flat directory. `data_selection_method` accepts `'all'`, `'new'` (skip already processed), or a list of glob patterns (e.g. `['*sub-01*', '*sub-02*']`) |
| `get_bids_files_to_process(bids_root, ...)` | Return `mne_bids.BIDSPath` objects from a BIDS dataset, with optional filters for subject, session, task, run, datatype, and extension |

**Supported raw file formats:** `.fif`, `.mat`, `.vhdr`, `.bdf`, `.cnt`, `.edf`, `.set`, `.egi`, `.mff`, `.nxe`, `.gdf`, `.data`, `.lay`, `.raw`.

---

### 9. ERP Statistics

`compute_sme` (in `apice/erp_statistics.py`, exposed as `apice.compute_sme`) computes the **Standardised Measurement Error** (SME; [Luck et al. 2021](https://doi.org/10.1111/psyp.13793)) — a bootstrap-based index of how reliably a mean-amplitude ERP measure can be estimated from the available trials. Lower SME indicates more stable ERP estimates.

```python
from apice import compute_sme

# Per-channel SME for a single condition
sme = compute_sme(epochs, condition='animal/bird',
                  start=0.3, stop=0.6,
                  n_iter=1000, random_state=42)   # shape (n_channels,)

# SME for a difference wave (cond1 − cond2)
sme_diff = compute_sme(epochs,
                       condition=['animal/bird', 'animal/mammal'],
                       start=0.3, stop=0.6)        # shape (n_channels,)

# ROI average → scalar
sme_roi = compute_sme(epochs, roi=['E55', 'E62', 'E79'],
                      start=0.3, stop=0.6)          # float
```

See the `compute_sme` docstring for full parameter descriptions.

---

### 10. Reports and Summaries

Each preprocessed recording gets one HTML report (`reports/<name>-preproc-raw-report.html`; with
`run_preprocessing` it also holds the initial steps and ICA) and each segmented recording another
(`reports/<name>-epo.html`). Both start with an **APICE summary** section (`apice/report.py`), followed by the
MNE views of the data (time series, PSD, artifact matrices, topographies, epochs, evoked responses).

**Preprocessing summary** (`add_preprocessing_summary`):

| Item | Content |
|---|---|
| Overview | recording; bad data, corrected data, bad times (s, segments) and bad channels at the end; thresholds after correction; APICE version; processing time |
| Artifacts after each step | figure and table: % bad data, bad times, bad channels and corrected data after each step |
| Processing steps | each APICE step with its duration, the masks after it, the threshold mode and the drift correction |
| Where the rejection came from | per detection step and detector: loops run, % flagged in the first loop, % newly flagged (all loops), % total after; post-detection steps |
| Corrections | per correction: % data corrected, corrected segments (number, duration, median), channels corrected, channels interpolated whole, bad data before -> after, bad data recovered, drift correction |
| Bad channels | every channel bad at some step: why (bad-channel detection, too much bad data after a given step, manual), interpolated, bad at the end, % bad samples |
| Thresholds | stored relative limits per detector (median [min, max] across channels), and whether the detection after correction reused them |
| Changes made by the user | manual bad channels, channels / bad times marked good, incorporated annotations (if any) |

**Epochs summary** (`add_epochs_summary`): counts (events, dropped by MNE, epochs, bad, good), epochs per
condition, rejection reasons (single and combined), the epoch summary per step (figure and tables) and the
channels interpolated per epoch.

The tables come from the artifacts objects: every step records in `artifacts.history` (saved in the sidecar)
its configuration, duration and statistics (`stats`: masks before / after; for corrections, corrected
segments, channels and bad data recovered; `detectors`: the per-detector table of the detection). The
functions of `apice.report` (`detectors_table`, `corrections_table`, `bad_channels_table`,
`thresholds_table`, `history_table`, `epochs_per_condition`, `rejection_reasons_table`) return them as
DataFrames.

**Summary files** (`summary/<name>-summary-preproc.csv`, `summary/<name>-summary-epo.csv`): one row per step.
Preprocessing: `%_corrected_data`, `%_bad_data`, `%_bad_channels`, `%_bad_times` and the splicing counts.
Epochs: `n_events` (events epoched), `n_dropped_mne` (dropped by MNE, e.g. outside the data),
`n_removed_bad` (bad epochs already removed), `n_epochs`, `n_bad_epochs`, `n_good_epochs`, the epoch length
and the percentages, including `%_bad_epochs`.

**Group summary** (`apice/group.py`): at the end of `run_preprocessing` and `run_segmentation`, one row per
recording of the whole output folder (also recordings processed in earlier runs), written to
`group/group-preproc.csv` / `group/group-epochs.csv` and a standalone HTML page next to each (flagged
recordings, a figure, statistics across recordings, the full table with flagged rows highlighted).

| | Columns | Flagged when (defaults) |
|---|---|---|
| Preprocessing (`group_summary_preprocessing`, from the raw sidecars) | duration, channels, `%_bad_data`, `%_bad_times`, `%_corrected_data`, bad channels (number, %, names), channels interpolated, processing time | bad times > `max_bad_times` (40 %), bad channels > `max_bad_channels` (20 %) |
| Epochs (`group_summary_epochs`, from the epochs sidecars and `-epo.fif` headers) | events, epochs, bad / good epochs, `%_bad_epochs`, `good: <condition>` per condition, rejection reasons | fewer than `min_good_epochs` (10) good epochs in a condition; `%_bad_epochs` > `max_bad_epochs` (off) |

`None` disables a criterion. `group_summary=False` turns the group summary off, and a dict sets the criteria,
e.g. `run_segmentation(..., group_summary={'min_good_epochs': 20})`. The functions can also be called on
their own: `apice.group.group_summary_epochs(output_dir, min_good_epochs=20)` returns the DataFrame. When
only the good epochs were saved (`save_only_good_epochs=True`), the epoch counts come from the recording's
`summary/<name>-summary-epo.csv`; a recording's conditions are those of its `event_id` (0 good epochs when all
its epochs were lost); a condition the recording does not have (e.g. another task in the same folder) is left
empty and not flagged.
