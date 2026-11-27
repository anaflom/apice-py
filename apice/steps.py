"""APICE steps on plain MNE objects (architecture step 1, prototype).

Each step takes and returns ``(raw, artifacts)``: a plain ``mne.io.Raw`` and
an ``ArtifactsRaw`` object kept next to it (see
``docs/architecture_notes.md``, section 3). Before the step the artifacts are
realigned to the data (if the Raw was changed with MNE), the changes the user
made to APICE's own marks are read back (deleted ``BAD_apice`` annotations
and channels removed from ``info['bads']`` become good, channels added to it
bad), and, if asked, annotations APICE did not generate are incorporated
(``incorporate``); after it, bad channels and bad times are exported to
``info['bads']`` and ``BAD_apice`` annotations, so MNE functions (epoching
with ``reject_by_annotation``, plotting, ...) see them.

Example::

    raw, art = read_raw_apice("sub-01_raw.fif")
    raw, art = detect_artifacts(raw, art)
    raw.plot()          # delete BAD_apice annotations, add 'my_bad' annotations
    raw, art = detect_artifacts(raw, art, incorporate=dict(pattern="my_bad*", remove=True))
    save_raw_apice(raw, art, "sub-01_clean_raw.fif")

``RawAPICE`` and the pipeline are unchanged; they will move to this API in a
later step.
"""

import warnings
from pathlib import Path

import mne

from apice import artifacts_sync as _sync
from apice.utils import get_cfg


def prepare(raw, artifacts=None, incorporate=None, verbose=True, **params):
    """Artifacts for ``raw``, realigned, with the user's changes read back.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Plain MNE Raw (loaded into memory if needed).
    artifacts : ArtifactsRaw | None
        Artifacts from a previous step. None: built from ``info['bads']`` and
        the APICE annotations of ``raw`` (``params`` go to ``ArtifactsRaw``).
    incorporate : dict | list of dict | None
        Annotations APICE did not generate to add to BCT, each as keyword
        arguments of ``ArtifactsRaw.incorporate_annotations`` (``pattern``,
        ``source``, ``remove``), e.g. ``dict(pattern="BAD_manual*", remove=True)``.

    Returns
    -------
    artifacts : ArtifactsRaw
    """
    is_epochs = isinstance(raw, mne.BaseEpochs)
    if not (isinstance(raw, mne.io.BaseRaw) or is_epochs):
        raise TypeError(f"Expected an mne.io.Raw or mne.Epochs, got {type(raw)}")
    if hasattr(raw, "artifacts"):
        raise TypeError("prepare expects a plain MNE object, not a RawAPICE / EpochsAPICE")
    if not raw.preload:
        raw.load_data()
    if artifacts is None:
        if is_epochs:
            from apice import artifacts_sync_epochs as _sync_ep
            artifacts = _sync_ep.from_mne(raw, verbose=verbose, **params)
        else:
            artifacts = _sync.from_mne(raw, verbose=verbose, **params)
        changed = True   # derive BC / BT once, as RawAPICE / EpochsAPICE at creation
    else:
        changed = bool(artifacts.align_to(raw, verbose=verbose))
        changed = bool(artifacts.sync_from(raw, verbose=verbose)) or changed
    if isinstance(incorporate, dict):
        incorporate = [incorporate]
    if incorporate and is_epochs:
        raise NotImplementedError("incorporating annotations is only available for continuous data")
    for kw in incorporate or []:
        changed = bool(artifacts.incorporate_annotations(raw, verbose=verbose, **kw)) or changed
    # BC / BT are re-derived before the next detection / correction only if
    # something changed (otherwise the step sees exactly what the previous one left)
    artifacts._rederive = getattr(artifacts, "_rederive", False) or changed
    return artifacts


def run_on_artifacts(inst, artifacts, func, step=None, cfg=None, verbose=True):
    """Generic step: prepare, run ``func(inst)`` (which may use ``artifacts``),
    record it in the history and export the marks. For steps that do not
    re-derive BC / BT (bad-epoch criteria, normalization, ...)."""
    artifacts = prepare(inst, artifacts, verbose=verbose)
    if step is not None:
        _record(artifacts, step, cfg)
    func(inst)
    artifacts.export_to(inst)
    return inst, artifacts


def _apice_version():
    try:
        from importlib.metadata import version
        return version("apice")
    except Exception:  # not installed (run from the repository)
        return "unknown"


def _record(artifacts, step, cfg):
    """Append the step to ``artifacts.history`` (saved in the sidecar)."""
    from datetime import datetime, timezone
    import json
    try:
        json.dumps(cfg)
        cfg_rec = cfg
    except TypeError:
        cfg_rec = str(cfg)
    artifacts.history.append(dict(step=step, cfg=cfg_rec, apice_version=_apice_version(),
                                  time=datetime.now(timezone.utc).isoformat(timespec="seconds")))


def _with_artifacts(raw, artifacts, func):
    """Run ``func(raw)`` with ``artifacts`` attached as ``raw.artifacts`` (as the
    detectors and corrections expect), then re-derive BC / BT and export."""
    if getattr(artifacts, "_rederive", False):
        artifacts.define_bcbt()  # apply the user's changes / realignment before the step
    artifacts._rederive = False
    raw.artifacts = artifacts
    try:
        func(raw)
    finally:
        del raw.artifacts
    artifacts.define_bcbt()
    artifacts.export_to(raw)
    return raw, artifacts


THRESHOLD_MODES = ("record", "recompute", "reuse")


def _detect(raw, artifacts, step, cfg_name, cfg, l_freq, h_freq, incorporate, verbose, thresholds="record"):
    from apice.artifacts_rejection import run_algorithms
    if thresholds not in THRESHOLD_MODES:
        raise ValueError(f"thresholds must be one of {THRESHOLD_MODES}, got {thresholds!r}")
    artifacts = prepare(raw, artifacts, incorporate=incorporate, verbose=verbose)
    cfg = get_cfg(cfg, cfg_name)
    _record(artifacts, step, dict(cfg=cfg, l_freq=l_freq, h_freq=h_freq, thresholds=thresholds))

    def run(r):
        artifacts.threshold_mode = thresholds   # read by the relative detectors (apice.thresholds)
        try:
            run_algorithms(r, cfg, l_freq=l_freq, h_freq=h_freq)
        finally:
            artifacts.threshold_mode = None
    return _with_artifacts(raw, artifacts, run)


def _correct(raw, artifacts, step, cls, cfg_name, cfg, incorporate, verbose):
    artifacts = prepare(raw, artifacts, incorporate=incorporate, verbose=verbose)
    cfg = get_cfg(cfg, cfg_name)
    _record(artifacts, step, cfg)
    return _with_artifacts(raw, artifacts, lambda r: cls(**cfg).correct(r))


_DETECT_DOC = """{summary}

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Plain MNE Raw; its data are not changed (only ``info['bads']`` and the
        ``BAD_apice`` annotations).
    artifacts : ArtifactsRaw | None
        Artifacts from a previous step, or None to start from ``raw``.
    cfg : None | str | pathlib.Path | dict
        Detection configuration; None loads ``{cfg_name}``.
    l_freq, h_freq : float | None
        Optional filter applied only while detecting.
    thresholds : {{'record', 'reuse', 'recompute'}}, default='record'
        Relative thresholds (see ``apice.thresholds``): 'record' computes them
        and stores them in ``artifacts.thresholds`` (by detector and channel);
        'reuse' applies the stored ones (recomputed, with a warning, where
        none match); 'recompute' computes and overwrites them (reset).
    incorporate : dict | list of dict | None
        Annotations to add to BCT before the step (see ``prepare``).

    Returns
    -------
    raw, artifacts
    """

_CORRECT_DOC = """{summary}

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Plain MNE Raw; its data are corrected in place.
    artifacts : ArtifactsRaw | None
        Artifacts from a previous step, or None to start from ``raw``.
    cfg : None | str | pathlib.Path | dict
        Correction configuration; None loads ``{cfg_name}``.
    incorporate : dict | list of dict | None
        Annotations to add to BCT before the step (see ``prepare``).

    Returns
    -------
    raw, artifacts
    """


def detect_bad_channels(raw, artifacts=None, cfg=None, l_freq=None, h_freq=None, incorporate=None,
                        verbose=True, thresholds="record"):
    return _detect(raw, artifacts, "detect_bad_channels", "detect_bad_channels_config.json", cfg,
                   l_freq, h_freq, incorporate, verbose, thresholds=thresholds)


def detect_glitches(raw, artifacts=None, cfg=None, l_freq=None, h_freq=None, incorporate=None,
                    verbose=True, thresholds="record"):
    return _detect(raw, artifacts, "detect_glitches", "detect_artifacts_glitches_config.json", cfg,
                   l_freq, h_freq, incorporate, verbose, thresholds=thresholds)


def detect_artifacts(raw, artifacts=None, cfg=None, l_freq=None, h_freq=None, incorporate=None,
                     verbose=True, thresholds="record"):
    return _detect(raw, artifacts, "detect_artifacts", "detect_artifacts_motion_config.json", cfg,
                   l_freq, h_freq, incorporate, verbose, thresholds=thresholds)


def correct_target_pca(raw, artifacts=None, cfg=None, incorporate=None, verbose=True):
    from apice.artifacts_correction import TargetPCA
    return _correct(raw, artifacts, "correct_target_pca", TargetPCA,
                    "correction_target_pca_config.json", cfg, incorporate, verbose)


def correct_spline_segments(raw, artifacts=None, cfg=None, incorporate=None, verbose=True):
    from apice.artifacts_correction import SegmentSphericalSplineInterpolation
    return _correct(raw, artifacts, "correct_spline_segments", SegmentSphericalSplineInterpolation,
                    "correction_spline_segments_config.json", cfg, incorporate, verbose)


def correct_spline_channels(raw, artifacts=None, cfg=None, incorporate=None, verbose=True):
    from apice.artifacts_correction import ChannelsSphericalSplineInterpolation
    return _correct(raw, artifacts, "correct_spline_channels", ChannelsSphericalSplineInterpolation,
                    "correction_spline_channels_config.json", cfg, incorporate, verbose)


for _f, _kind, _summary, _cfg in [
        (detect_bad_channels, _DETECT_DOC, "Detect bad channels.", "detect_bad_channels_config.json"),
        (detect_glitches, _DETECT_DOC, "Detect glitches.", "detect_artifacts_glitches_config.json"),
        (detect_artifacts, _DETECT_DOC, "Detect artifacts (default: the pipeline's motion detection).",
         "detect_artifacts_motion_config.json"),
        (correct_target_pca, _CORRECT_DOC, "Correct short artifacts with target PCA.",
         "correction_target_pca_config.json"),
        (correct_spline_segments, _CORRECT_DOC,
         "Correct bad segments with segment-wise spherical spline interpolation.",
         "correction_spline_segments_config.json"),
        (correct_spline_channels, _CORRECT_DOC,
         "Correct bad channels with spherical spline interpolation.",
         "correction_spline_channels_config.json")]:
    _f.__doc__ = _kind.format(summary=_summary, cfg_name=_cfg)


def read_raw_apice(fname, verbose=True, **params):
    """Read a ``.fif`` file and its APICE sidecar (``<name>-apice.npz``).

    Without a sidecar, or when it cannot be realigned to the data, the
    artifacts are rebuilt from ``info['bads']`` and the APICE annotations (with
    a warning: channel-time masks, thresholds and rejection reasons are lost).
    A recording APICE has not processed (no APICE annotations) needs no sidecar.

    Returns
    -------
    raw : mne.io.Raw
    artifacts : ArtifactsRaw
    """
    raw = mne.io.read_raw_fif(fname, preload=True, verbose="ERROR")
    side = _sync.sidecar_path(fname)
    if side.exists():
        try:
            art = _sync.read(side, raw, verbose=verbose)
        except _sync.AlignmentError as err:
            warnings.warn(f"{side.name} does not match {Path(fname).name} ({err}); artifacts rebuilt "
                          "from info['bads'] and the annotations", stacklevel=2)
        else:
            art.sync_from(raw, verbose=verbose)
            return raw, art
    elif _sync.apice_marks(raw).any():
        warnings.warn(f"no APICE sidecar file ({side.name}); artifacts rebuilt from info['bads'] and the "
                      "APICE bad-time annotations (channel-time masks and the rest are lost)", stacklevel=2)
    return raw, _sync.from_mne(raw, verbose=verbose, **params)


def save_raw_apice(raw, artifacts, fname, overwrite=False, verbose=True):
    """Export the marks to ``raw``, save it as ``.fif`` and the artifacts as its sidecar."""
    artifacts = prepare(raw, artifacts, verbose=verbose)
    artifacts.export_to(raw)
    raw.save(fname, overwrite=overwrite, verbose="ERROR")
    artifacts.save(_sync.sidecar_path(fname), overwrite=overwrite)


# ------------------------------------------------------------------- epochs
def segment(raw, artifacts, events, event_id, reject_by_annotation=False, verbose=True, **epoching_kwargs):
    """Epoch ``raw`` and transfer its artifact masks.

    Returns plain ``mne.Epochs`` (loaded) and their ``ArtifactsEpochs``; the
    bad epochs and reasons go to ``epochs.metadata`` (``apice_bad``,
    ``apice_reasons``). ``reject_by_annotation=False`` by default, so the
    ``BAD_apice`` bad times do not make MNE drop epochs at epoching: APICE
    marks them and ``define_bad_epochs`` decides (with reasons).
    ``epoching_kwargs`` go to ``mne.Epochs`` (tmin, tmax, baseline, ...).
    """
    from apice import artifacts_sync_epochs as _sync_ep
    artifacts = prepare(raw, artifacts, verbose=verbose)
    return _sync_ep.segment(raw, artifacts, events, event_id, reject_by_annotation=reject_by_annotation,
                            verbose=verbose, **epoching_kwargs)


def read_epochs_apice(fname, verbose=True, **params):
    """Read an epochs ``.fif`` file and its APICE sidecar (``<name>-apice.npz``).

    Without a sidecar (or one that cannot be realigned), the artifacts are
    rebuilt from ``info['bads']`` and the ``apice_bad`` / ``apice_reasons``
    metadata columns, with a warning when those columns show it is an APICE
    output (BCT, BT and the per-epoch bad channels are then lost). Epochs saved
    by ``EpochsAPICE.export`` (``-artifacts.csv``) are read without loss.

    Returns
    -------
    epochs : mne.Epochs
    artifacts : ArtifactsEpochs
    """
    from apice import artifacts_sync_epochs as _sync_ep
    epochs = mne.read_epochs(fname, preload=True, verbose="ERROR")
    side = _sync.sidecar_path(fname)
    legacy = Path(fname).with_name(Path(fname).stem + "-artifacts.csv")
    if side.exists():
        try:
            art = _sync_ep.read(side, epochs, verbose=verbose)
        except _sync.AlignmentError as err:
            warnings.warn(f"{side.name} does not match {Path(fname).name} ({err}); artifacts rebuilt "
                          "from info['bads'] and the metadata", stacklevel=2)
        else:
            art.sync_from(epochs, verbose=verbose)
            return epochs, art
    elif legacy.exists():
        from apice.io import load_epochapice
        ep = load_epochapice(fname, verbose="ERROR")
        art = ep.artifacts
        from apice.artifacts_sync_epochs import init_layers
        bcm = art.BCmanual.copy()
        init_layers(art, epochs)
        art.BCmanual = bcm
        art.export_to(epochs)
        return epochs, art
    elif epochs.metadata is not None and _sync_ep.BAD_COLUMN in epochs.metadata.columns:
        warnings.warn(f"no APICE sidecar file ({side.name}); artifacts rebuilt from info['bads'] and the "
                      "epochs metadata (channel-time masks and the rest are lost)", stacklevel=2)
    return epochs, _sync_ep.from_mne(epochs, verbose=verbose, **params)


def save_epochs_apice(epochs, artifacts, fname, overwrite=False, verbose=True):
    """Export the marks to ``epochs``, save them as ``.fif`` and the artifacts as the sidecar."""
    artifacts = prepare(epochs, artifacts, verbose=verbose)
    artifacts.export_to(epochs)
    epochs.save(fname, overwrite=overwrite, verbose="ERROR")
    artifacts.save(_sync.sidecar_path(fname), overwrite=overwrite)
