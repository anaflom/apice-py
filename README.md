# APICE-Py: An Open-Source MNE-Python Pipeline for Scalable EEG Preprocessing

APICE-Py is a modular and scalable EEG preprocessing pipeline built on top of [MNE-Python](https://mne.tools). It is designed for researchers and practitioners who require reproducible, customizable, and efficient preprocessing of EEG datasets. With support for batch processing, clear logging, and flexible parameters, APICE-Py accelerates EEG analysis workflows in both academic and clinical settings.

---

## Contents

- [Features](#-features)
- [What’s New in v0.2.0](#-whats-new-in-v020)
- [Installation](#installation)
- [Sample Data](#-sample-data)
- [Project Structure](#project-structure)
- [Usage](#usage)
- [Documentation](#-documentation)
- [Citation](#-citation)
- [Planned work](#️-planned-work)
- [Contributing](#-contributing)
- [License](#-license)
- [Acknowledgements](#-acknowledgements)

---

## 🚀 Features


- 🧠 Built with [MNE-Python](https://mne.tools): works on plain `mne.io.Raw` / `mne.Epochs` objects
- 🧩 Modular: run the whole pipeline or single steps (only bad channels, only artifact detection, ...)
- ⚙️ Configurable via JSON files or the `standard_conf` API
- 🗂️ Batch-friendly design, with a group summary across recordings
- 🧼 Includes filtering, artifact detection and correction, epoching and bad-epoch rejection
- 🔍 ICA with automatic component labeling via [mne-icalabel](https://mne.tools/mne-icalabel)
- 📄 Generates HTML preprocessing and segmentation reports
- 🔧 Programmatic configuration API (`standard_conf.py`) for custom pipelines
- 📐 ERP statistics: computes the Standard Measurement Error (SME)
- 📦 Optional BIDS format support
- 🧾 Outputs summary tables using PrettyTable and Tabulate
- 📊 Plots EEG data using Matplotlib and Seaborn
- ✅ Python 3.12+ support

---

## 🆕 What’s New in v0.2.0

Changes since v0.1.0:

**Data structures: plain MNE objects + artifacts** → [pipeline docs §3](docs/pipeline.md#3-data-structures)
- APICE works on plain `mne.io.Raw` / `mne.Epochs`. The artifact masks live in a separate `ArtifactsRaw` / `ArtifactsEpochs` object; the former `RawAPICE` / `EpochsAPICE` classes are removed.
- The marks MNE needs are copied into the MNE object: bad channels in `info['bads']`, bad times as `BAD_apice` annotations, bad epochs in the `apice_bad` / `apice_reasons` metadata columns.
- Everything else (masks, where each mark came from, thresholds, processing history) is saved in a sidecar file `<name>-apice.npz` next to the `.fif`; read and write both with `read_raw_apice` / `save_raw_apice` and `read_epochs_apice` / `save_epochs_apice`.
- If the MNE object was changed (cropped, resampled, channels dropped), the artifacts are realigned, or an error is raised when that is not possible.
- Manual edits made in MNE (bad channels added or removed, APICE annotations deleted, `apice_bad` changed) are read back, and other annotations can be included with `incorporate_annotations`.

**Modular steps**
- Every step is a method of the artifacts object (`detect_bad_channels`, `detect_glitches`, `detect_artifacts`, `correct_target_pca`, `correct_spline_segments`, `correct_spline_channels`, `segment`, `define_bad_epochs`, `remove_bad_epochs`, `normalize`, ...), so single steps can be run on their own and combined with manual edits.
- Each step is recorded in `artifacts.history` with its configuration, duration and statistics.
- Recorded reference channels (e.g. `VREF`) are declared once (`reference_channels`) and handled inside every step while they are flat: never marked bad, not counted when bad channels and bad times are derived, never interpolated; ICA leaves them out of the fit or re-references back to them. → [pipeline docs §1.2](docs/pipeline.md#reference-channels)

**Artifact detection** → [pipeline docs §5–6](docs/pipeline.md#5-detection-algorithm-classes)
- Detection engine rewrite: named algorithm groups, loop-based iteration with early stopping, new `FlatChannel` detector; default JSON configs in `apice/default_cfg/`, custom configs via the `ArtifactsConfiguration` and `standard_conf` APIs.
- `define_bcbt_functional`: fixed-point BC/BT derivation guaranteeing mutual consistency. → [pipeline docs §1.2](docs/pipeline.md#inferring-bad-channels-and-bad-times)
- Frozen thresholds: the relative thresholds of the artifact detection after correction reuse those set before correction (`thresholds_after_correction='reuse'`, default), instead of being recomputed on cleaner data.

**Artifact correction**
- Segment-wise spline splicing aligns each channel only at the boundaries where it was corrected (bug fix: the original shifted all good channels at every boundary); long corrected segments do not shift the data after them (`splice_max_gap`); optional `'trend'` and `'adaptive'` splicing.
- Drift correction inside Target PCA and the segment-wise spline correction, set by a `baseline` entry in their configurations (`l_freq` in Hz, or `"data"` to follow the data's high-pass); a warning when it differs from the data's high-pass.
- Parallelised spline interpolation, with three modes: `'channels'`, `'segments'`, `'auto'`.
- The differences from the original MATLAB APICE are listed in [pipeline docs §1.6](docs/pipeline.md#16-differences-from-the-original-apice-matlab).

**Recording boundaries** → [pipeline docs §1.7](docs/pipeline.md#17-recording-boundaries)
- Boundaries from concatenated files, EEGLAB `boundary` events and BrainVision `New Segment` markers are recognised (`boundaries='auto'`, default) and converted to MNE's `BAD boundary` / `EDGE boundary` pair.
- Filtering (with EEGLAB-like edge padding), ZapLine, resampling, detection features, masking, Target PCA, segment-wise spline and splicing run on each part between boundaries; thresholds are still computed over the whole recording. Epochs spanning a boundary are dropped.

**Filtering and ICA**
- ZapLine spatial line-noise filter (de Cheveigné 2020) replacing the classic notch.
- ICA sub-pipeline: pre-ICA detection on a working copy, 1 Hz-filtered fit, automatic component labelling via [mne-icalabel](https://mne.tools/mne-icalabel); install its dependencies with `pip install -e ".[ica]"`. → [pipeline docs §1.3](docs/pipeline.md#13-ica-optional)

**Epochs**
- Bad-epoch removal for selected rejection reasons only, manual bad epochs, and epoch normalization.

**Reports and summaries** → [pipeline docs §10](docs/pipeline.md#10-reports-and-summaries)
- The HTML reports start with an APICE summary: overview, artifacts after each step, where the rejection came from (per detector), corrections, bad channels, thresholds and manual changes; the segmentation report adds epochs per condition and rejection reasons.
- Group summary across the recordings of an output folder (CSV and HTML), flagging recordings with too much bad data or too few good epochs per condition.

**ERP statistics**
- `compute_sme` computes the Standardized Measurement Error (SME) on epochs, absolute or relative.

**Scripts, tutorial and tests**
- Ready-to-run scripts `script_pipeline_preprocessing.py` and `script_pipeline_segmentation.py` with BIDS support, and `script_create_custom_configuration.py`.
- The tutorial notebook `apice_tutorial.ipynb` shows the pipeline, single steps, manual edits and custom configurations.
- Test suite on synthetic EEG with known artifacts, run on GitHub Actions; many bug fixes in detection, correction, epoch rejection, ICA cleaning and the pipeline.

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/neurokidslab/apice-py.git
cd apice-py
git switch feature/architecture
```

If your Git version does not support `git switch`, use:

```bash
git checkout feature/architecture
```

### 2. Create and activate a Python environment (recommended)

Using conda (recommended) — install into the [MNE conda environment](https://mne.tools/stable/install/index.html):

```bash
conda activate mne
```

Or using venv:

```bash
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
.venv\Scripts\activate     # Windows
```

### 3. Install APICE in editable mode

```bash
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e .
```

This installs the package from `pyproject.toml` and links the local source, so changes in the `apice/` folder are immediately available without reinstalling.

Optional extras:

```bash
python -m pip install -e ".[ica]"    # ICA step (apply_ica=True): python-picard, scikit-learn, onnxruntime (ICLabel)
python -m pip install -e ".[test]"   # running the tests: pytest, scikit-learn
```

Optional: if you only want to install dependency pins from the requirements file, run:

```bash
python -m pip install -r requirements.txt
```

Note: Python >= 3.12 is required.

---
## 📂 Sample Data

For sample input raw data, use the data in `test_data/raw`

---
## Project Structure

```text
apice-py/
├── apice/                          # Package source code
│   ├── __init__.py
│   ├── pipeline.py                 # High-level preprocessing pipeline entry points
│   ├── artifacts_detection.py      # Artifact detection methods
│   ├── artifacts_correction.py     # Artifact correction methods
│   ├── artifacts_rejection.py      # Artifact rejection methods
│   ├── artifacts_structure.py      # ArtifactsRaw / ArtifactsEpochs: masks and processing steps
│   ├── artifacts_sync.py           # Masks <-> plain MNE Raw: realign, export, user changes, sidecar
│   ├── artifacts_sync_epochs.py    # The same for epochs; segmentation
│   ├── epochs_rejection.py         # Bad-epoch criteria, epoch normalization and plots
│   ├── steps.py                    # Processing steps on (MNE object, artifacts); read / save
│   ├── thresholds.py               # Stored relative thresholds (reused after correction)
│   ├── io.py                       # File discovery (folders, BIDS)
│   ├── filter.py                   # Filtering utilities
│   ├── ica.py                      # ICA helpers (component correlation & cleaning)
│   ├── electrode_positions.py      # Electrode position helpers
│   ├── pipeline_utils.py           # Summary classes and pipeline logging
│   ├── report.py                   # APICE summary sections of the HTML reports
│   ├── group.py                    # Group summary across recordings (CSV + HTML)
│   ├── erp_statistics.py           # ERP statistics (compute_sme)
│   ├── standard_conf.py            # Programmatic configuration builder functions
│   ├── _create_default_configuration.py  # Regenerates default JSON configs
│   ├── utils.py                    # Utility functions and config loading
│   └── default_cfg/                # Default JSON configurations bundled with the package
├── docs/                           # Pipeline documentation and architecture notes
├── tests/                          # Test suite (synthetic EEG with known artifacts)
├── test_data/                      # Example recording and its outputs
├── electrode_layout/               # Example montage files (.sfp)
├── apice_tutorial.ipynb            # Tutorial notebook
├── script_create_custom_configuration.py
├── script_pipeline_preprocessing.py
├── script_pipeline_segmentation.py
├── pyproject.toml                  # Build system and package metadata
├── requirements.txt                # Optional dependency install list
├── LICENSE
└── README.md
```

---
## Usage

### 1. Run the default preprocessing script

Edit paths and parameters in `script_pipeline_preprocessing.py`, then run:

```bash
python script_pipeline_preprocessing.py
```

This script calls `run_preprocessing(...)` from `apice.pipeline` and writes preprocessed outputs to your configured output directory.

### 2. Run the default segmentation script

Edit paths and segmentation settings in `script_pipeline_segmentation.py`, then run:

```bash
python script_pipeline_segmentation.py
```

This script calls `run_segmentation(...)` from `apice.pipeline` and can save epochs, evokeds, report, summary, and config files.

Each preprocessed recording is saved as a `.fif` (bad channels in `info['bads']`, bad times as `BAD_apice`
annotations, so plain MNE code uses them) plus a sidecar `<name>-apice.npz` with all artifact masks, provenance
and the processing history; read both with `apice.read_raw_apice` / `apice.read_epochs_apice`.

At the end of a run, both scripts write a group summary of the output folder (`group/group-preproc.html`,
`group/group-epochs.html` and CSVs): one row per recording with % bad data, bad channels and good epochs per
condition, flagging recordings with too much bad data or too few good epochs
([pipeline docs §10](docs/pipeline.md#10-reports-and-summaries)).

### 3. Use APICE from your own Python code

The notebook `apice_tutorial.ipynb` shows the pipeline, single steps, manual edits and custom configurations
(running it regenerates the example outputs in `test_data/`).

```python
from apice.pipeline import run_preprocessing, run_segmentation

# Run preprocessing on your dataset
run_preprocessing(input_dir, output_dir, ...)

# Run segmentation on preprocessed data
run_segmentation(input_dir, output_dir, kwargs_events_from_annotations, event_time_window, ...)
```

Single APICE steps work on plain MNE objects; the artifact marks are kept in an `ArtifactsRaw` /
`ArtifactsEpochs` object next to the data:

```python
import mne
from apice import ArtifactsRaw, save_raw_apice

raw = mne.io.read_raw_fif("sub-01_raw.fif", preload=True)
raw.filter(0.1, 40)                   # APICE expects filtered data
art = ArtifactsRaw.from_raw(raw)
art.detect_bad_channels(raw)          # only bad channels ...
art.detect_artifacts(raw)             # ... or only artifact detection, corrections, etc.
print(raw.info["bads"], art.history)
save_raw_apice(raw, art, "sub-01-preproc-raw.fif")

events, event_id = mne.events_from_annotations(raw)
epochs, eart = art.segment(raw, events, event_id, tmin=-0.2, tmax=0.8, baseline=None)
eart.define_bad_epochs(epochs)        # bad epochs (artifacts, distance, GFP)
eart.remove_bad_epochs(epochs)        # drop them (or only some reasons: reasons=["artifacts"])
```

### 4. Customize pipeline configurations

`script_create_custom_configuration.py` uses the `standard_conf` API to build configurations with custom parameters and save them as JSON files. Edit the parameter values in the script, set `OUTPUT_DIR` to your target folder, and run it:

```bash
python script_create_custom_configuration.py
```

You can also call the configuration functions directly in your own code:

```python
from apice.standard_conf import cfg_detect_artifacts_motion, cfg_correction_spline_channels

# Build a custom motion artifact detection config
cfg = cfg_detect_artifacts_motion(rejection_level=3, max_loops=5)
```

### 5. Compute ERP statistics

```python
from apice import compute_sme, read_epochs_apice

# Standardized Measurement Error of the mean amplitude 100-400 ms, per channel
epochs, eart = read_epochs_apice("sub-01-preproc-raw-epo.fif")
sme = compute_sme(epochs, condition="animal/bird", start=0.1, stop=0.4)
```

---
## 📖 Documentation

- **[Pipeline documentation](docs/pipeline.md)** — conceptual overview of all processing steps (filtering, artifact detection, correction, segmentation) and a technical reference for all main classes, configuration files, and IO functions.
- **[Published documentation](https://zenodo.org/records/17151631)** — examples and customisation guide for the published release (v0.1.0).

---
## 📖 Citation

If you use APICE-Py in your research, please cite:

- Lorenzo, J., Formento Moletta, N., Fló, A., & Dehaene-Lambertz, G. (2025). *APICE-Py: An Open-Source MNE-Python Pipeline for Scalable EEG Preprocessing* (Version 0.1.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.17151631
- Fló, A., Gennari, G., Benjamin, L., & Dehaene-Lambertz, G. (2022). Automated Pipeline for Infants Continuous EEG (APICE): A flexible pipeline for developmental cognitive studies. *Developmental Cognitive Neuroscience*, *54*, 101077. https://doi.org/10.1016/j.dcn.2022.101077


---
## 🗺️ Planned work

- TO DO: mark and unmark bad epochs from the epochs plot. `epochs.plot()` neither shows
  APICE's bad epochs (kept in the data, flagged in `metadata['apice_bad']`) nor reports the
  clicks: on close MNE drops the clicked epochs (`'USER'` in `drop_log`), and
  `ArtifactsEpochs.align_to` then only removes them, without recording a manual rejection.
  Plan: an APICE plot that opens with APICE's bad epochs marked and, on close, records the
  changes as manual decisions (marked → bad, reason 'manual'; unmarked → good) instead of
  dropping them.
- TO CHECK: with recording boundaries, data far from any boundary (> 30 s) differ between
  `boundaries='auto'` and `None` (RMS 8 µV, data 23 µV, one development recording; see
  [pipeline docs §1.7](docs/pipeline.md)). Possibly splicing offsets restarting at each run
  and the per-run drift correction; not yet examined.
- Max-change detector: mark only the samples between the window minimum and maximum (plus a
  margin) instead of the whole window.
- Thresholds: mixture models giving per-sample artifact probabilities that can be combined
  across detectors.
- Line noise: port ZapLine-plus (Klug & Kloosterman, 2022) to replace the current `ZapLine`
  (fixed 30 s chunks, fixed frequency): automatic detection of the noise frequency, adaptive
  chunks, per-chunk number of components, and the check that reduces cleaning when the
  spectrum dips below the neighbouring frequencies (over-cleaning).
- Detection methods for low-density recordings; reporting improvements.

---
## 🤝 Contributing
Contributions are welcome! Feel free to:

- Open an issue to report bugs or request features
- Suggest ideas for pipeline extensions

---
## 📜 License
This project is licensed under the Apache-2.0 license. See `LICENSE` for details.

---
## ✨ Acknowledgements
- Built with MNE-Python, an open-source EEG/MEG analysis package
- Inspired by best practices in open neuroscience workflows

