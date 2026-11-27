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
    if not isinstance(raw, mne.io.BaseRaw):
        raise TypeError(f"Expected an mne.io.Raw, got {type(raw)}")
    if hasattr(raw, "artifacts"):
        raise TypeError("prepare expects a plain MNE Raw, not a RawAPICE")
    if not raw.preload:
        raw.load_data()
    if artifacts is None:
        artifacts = _sync.from_mne(raw, verbose=verbose, **params)
    else:
        artifacts.align_to(raw, verbose=verbose)
        artifacts.sync_from(raw, verbose=verbose)
    if isinstance(incorporate, dict):
        incorporate = [incorporate]
    for kw in incorporate or []:
        artifacts.incorporate_annotations(raw, verbose=verbose, **kw)
    return artifacts


def _run(raw, artifacts, cfg_name, cfg, l_freq, h_freq):
    from apice.artifacts_rejection import run_algorithms
    cfg = get_cfg(cfg, cfg_name)
    artifacts.define_bcbt()  # apply the manual layers before detecting
    raw.artifacts = artifacts  # the detectors read raw.artifacts
    try:
        run_algorithms(raw, cfg, l_freq=l_freq, h_freq=h_freq)
    finally:
        del raw.artifacts
    artifacts.define_bcbt()
    artifacts.export_to(raw)
    return raw, artifacts


def detect_artifacts(raw, artifacts=None, cfg=None, l_freq=None, h_freq=None, incorporate=None,
                     verbose=True):
    """Detect artifacts (default: the pipeline's motion detection configuration).

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Plain MNE Raw; its data are not changed (only ``info['bads']`` and the
        ``BAD_apice`` annotations).
    artifacts : ArtifactsRaw | None
        Artifacts from a previous step, or None to start from ``raw``.
    cfg : None | str | pathlib.Path | dict
        Detection configuration; None loads ``detect_artifacts_motion_config.json``.
    l_freq, h_freq : float | None
        Optional filter applied only while detecting.
    incorporate : dict | list of dict | None
        Annotations to add to BCT before detecting (see ``prepare``).

    Returns
    -------
    raw, artifacts
    """
    artifacts = prepare(raw, artifacts, incorporate=incorporate, verbose=verbose)
    return _run(raw, artifacts, "detect_artifacts_motion_config.json", cfg, l_freq, h_freq)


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
