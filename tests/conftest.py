"""Shared fixtures for the APICE-Py test-suite.

Baseline metrics
----------------
Tests that measure detection quality call the ``baseline`` fixture::

    baseline("glitch/32ch", sample_metrics(detected, truth))

All recorded numbers are printed in a table at the end of the pytest run
(terminal summary) and, if the environment variable ``APICE_BASELINE_JSON``
is set, written to that path as JSON.  They are the reference point for
future algorithm / threshold changes.
"""

from __future__ import annotations

import contextlib
import io
import json
import os

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

_BASELINE: dict[str, dict] = {}


@pytest.fixture
def baseline():
    def _record(name: str, metrics: dict) -> dict:
        _BASELINE[name] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()}
        return metrics
    return _record


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    if not _BASELINE:
        return
    tr = terminalreporter
    tr.section("APICE detection baseline (sample level)")
    cols = ["recall", "precision", "fpr", "tp", "fp", "fn"]
    tr.write_line(f"{'case':<44}" + "".join(f"{c:>11}" for c in cols))
    for name in sorted(_BASELINE):
        m = _BASELINE[name]
        row = "".join(f"{m.get(c, ''):>11}" for c in cols)
        tr.write_line(f"{name:<44}{row}")
    out = os.environ.get("APICE_BASELINE_JSON")
    if out:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(_BASELINE, f, indent=2, sort_keys=True)
        tr.write_line(f"baseline written to {out}")


def quiet(func, *args, **kwargs):
    """Call ``func`` with stdout suppressed (APICE is very chatty)."""
    with contextlib.redirect_stdout(io.StringIO()):
        return func(*args, **kwargs)


def set_highpass(inst, l_freq):
    """Record a high-pass in ``inst.info['highpass']`` as if the data had been
    filtered (as ``raw.filter`` does). The drift correction of the splicing
    corrections follows it by default (``baseline l_freq='data'``), and fails on
    unfiltered data (``info['highpass'] == 0``, as synthetic data have)."""
    with inst.info._unlock():
        inst.info["highpass"] = l_freq
    return inst


def attach_artifacts(inst, **params):
    """Copy of an MNE Raw / Epochs with its Artifacts attached as ``.artifacts``.

    For tests that call detectors, corrections or internal functions directly
    (the Artifacts methods do the same attaching during a step). BC / BT are
    derived once, as for new artifacts in a step."""
    import mne
    from apice.artifacts_structure import ArtifactsEpochs, ArtifactsRaw
    x = inst.copy().load_data()
    if isinstance(x, mne.io.BaseRaw):
        art = ArtifactsRaw.from_raw(x, verbose=False, **params)
    else:
        art = ArtifactsEpochs.from_epochs(x, verbose=False, **params)
    art.define_bcbt()
    x.artifacts = art
    return x


def step(x, name, *args, **kwargs):
    """Run the Artifacts method ``name`` (``detect_*``, ``correct_*``,
    ``define_bad_epochs*``, ``remove_bad_epochs``, ...) on an object from
    ``attach_artifacts``; the artifacts are detached during the call, as the
    methods take a plain MNE object. ``'segment_continuous_data'`` (events,
    event_id, epoching_kwargs) returns the epochs with their artifacts attached."""
    art = x.artifacts
    del x.artifacts
    try:
        if name == "segment_continuous_data":
            events, event_id = args[:2]
            kw = dict(kwargs.get("epoching_kwargs", args[2] if len(args) > 2 else {}))
            ep, eart = art.segment(x, events, event_id, **kw)
            ep.artifacts = eart
            return ep
        return getattr(art, name)(x, *args, **kwargs)
    finally:
        x.artifacts = art


DETECT_CFG = dict(detect_bad_channels="detect_bad_channels_config.json",
                  detect_glitches="detect_artifacts_glitches_config.json",
                  detect_artifacts="detect_artifacts_motion_config.json")
CORRECT_CFG = dict(correct_target_pca=("TargetPCA", "correction_target_pca_config.json"),
                   correct_spline_segments=("SegmentSphericalSplineInterpolation",
                                            "correction_spline_segments_config.json"),
                   correct_spline_channels=("ChannelsSphericalSplineInterpolation",
                                            "correction_spline_channels_config.json"))


def reference_step(x, name, cfg=None):
    """Reference for the Artifacts steps: what the former RawAPICE /
    EpochsAPICE methods did, on an object from ``attach_artifacts``: run the
    detectors (``run_algorithms``) or the correction class, then derive BC / BT."""
    from apice.utils import get_cfg
    if name in DETECT_CFG:
        from apice.artifacts_rejection import run_algorithms
        run_algorithms(x, get_cfg(cfg, DETECT_CFG[name]))
    else:
        import apice.artifacts_correction as AC
        cls, cfg_name = CORRECT_CFG[name]
        getattr(AC, cls)(**get_cfg(cfg, cfg_name)).correct(x)
    x.artifacts.define_bcbt()


@pytest.fixture
def run_quiet():
    return quiet


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    import matplotlib.pyplot as plt
    plt.close("all")


@pytest.fixture(autouse=True)
def _numpy_errstate():
    # The library divides by zero / takes logs of zeros in a few places on
    # purpose; keep the test output readable.
    with np.errstate(all="ignore"):
        yield
