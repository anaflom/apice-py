"""Python library for automated EEG artifact detection and correction.

APICE (Artifact Processing In Continuous EEG) provides a modular, configurable
pipeline for detecting and correcting physiological and instrumental artifacts
in EEG recordings. It works on plain MNE objects (``mne.io.Raw``,
``mne.Epochs``) and keeps its artifact masks next to them, in
``ArtifactsRaw`` / ``ArtifactsEpochs`` objects saved as a sidecar file; bad
channels and bad times are also written to the MNE objects (``info['bads']``,
``BAD_apice`` annotations) so MNE functions use them. Detection combines
several algorithms (amplitude, spectral, cross-electrode correlation);
correction uses target PCA and spherical spline interpolation.

Key Features:
    - Configurable multi-algorithm artifact detection
    - Spatial and temporal artifact correction
    - Optional BIDS format support
    - Detailed logging and HTML reports

Main Classes:
    ArtifactsRaw : Artifact masks of continuous data, with the processing steps as methods
    ArtifactsEpochs : Artifact masks of epochs, with bad-epoch rejection

Main Functions:
    run_preprocessing : High-level preprocessing pipeline
    run_segmentation : Epoching and bad-epoch detection pipeline
    read_raw_apice, read_epochs_apice : Read data and their artifacts
    save_raw_apice, save_epochs_apice : Save data and their artifacts

See Also:
    mne : MEG/EEG signal processing library
    mne_bids : BIDS format support for MNE

Examples:
    Load and preprocess EEG data:
    >>> from apice import run_preprocessing
    >>> run_preprocessing(input_dir='raw/', output_dir='preproc/')

    Work directly with data objects:
    >>> from apice import ArtifactsRaw
    >>> art = ArtifactsRaw.from_raw(raw)
    >>> art.detect_artifacts(raw)
    >>> art.plot_artifact_structure()
"""

import mne
from mne.io import read_raw

from apice.artifacts_structure import ArtifactsRaw, ArtifactsEpochs
from apice.steps import read_raw_apice, read_epochs_apice, save_raw_apice, save_epochs_apice
from apice.pipeline import run_preprocessing, run_segmentation
from apice.erp_statistics import compute_sme
