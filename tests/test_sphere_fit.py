"""Head-sphere fit used as the spherical-spline interpolation origin.

Reading an EEGLAB file (e.g. OpenNeuro ds002718) and picking the EEG channels
leaves NaN points in ``info['dig']`` (from the dropped EOG/ECG channels).
Those NaNs used to make the sphere fit degenerate (radius 0, origin at
1000 mm) with only warnings, and interpolation silently used that origin.
"""

import warnings
from copy import deepcopy

import mne
import numpy as np
import pytest

from apice import electrode_positions as ep


def _info_with_nan_dig(n_nan=3):
    montage = mne.channels.make_standard_montage("easycap-M1")
    ch_names = montage.ch_names[:64]
    info = mne.create_info(ch_names, 250.0, "eeg")
    info.set_montage(montage)
    eeg_dig = [d for d in info["dig"] if d["kind"] == mne.io.constants.FIFF.FIFFV_POINT_EEG]
    with info._unlock():
        for i in range(n_nan):
            d = deepcopy(eeg_dig[0])
            d["r"] = np.full(3, np.nan)
            d["ident"] = 1000 + i
            info["dig"].append(d)
    return info


def test_reference_fit_without_nan():
    info = _info_with_nan_dig(n_nan=0)
    radius, origin, _ = ep.fit_sphere_to_headshape(info)
    assert 0.08 <= radius <= 0.10
    assert np.linalg.norm(origin[:2]) < 0.02


def test_nan_dig_points_are_ignored():
    info = _info_with_nan_dig(n_nan=3)
    hsp = ep.get_fitting_dig(info)
    assert np.all(np.isfinite(hsp))

    ref = ep.fit_sphere_to_headshape(_info_with_nan_dig(n_nan=0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no 'radius 0.0 cm' / '1000 mm' warnings
        radius, origin, _ = ep.fit_sphere_to_headshape(info)
    assert 0.08 <= radius <= 0.10
    np.testing.assert_allclose(radius, ref[0])
    np.testing.assert_allclose(origin, ref[1], atol=1e-9)
    # the interpolation origin is the same sensible fit
    np.testing.assert_allclose(ep._check_origin("auto", info), ref[1], atol=1e-9)


def test_too_few_finite_points_raises():
    info = _info_with_nan_dig(n_nan=3)
    with info._unlock():
        for d in info["dig"][6:-3]:  # keep fiducials, 3 EEG points, the NaNs
            d["kind"] = mne.io.constants.FIFF.FIFFV_POINT_HPI
    with pytest.raises(ValueError, match="at least 4 required"):
        ep.get_fitting_dig(info, ("eeg",))


def test_nan_points_give_degenerate_raw_fit_that_is_rejected():
    """The unfiltered fit on NaN points is degenerate; the check catches it."""
    info = _info_with_nan_dig(n_nan=3)
    pts = np.array([d["r"] for d in info["dig"]
                    if d["kind"] == mne.io.constants.FIFF.FIFFV_POINT_EEG])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        radius, origin = ep._fit_sphere(pts, disp=False)
    with pytest.raises(RuntimeError, match="degenerate"):
        ep._check_sphere_fit(radius, origin)


@pytest.mark.parametrize("radius, origin", [
    (0.0, [0.0, 0.0, 0.04]),
    (-0.05, [0.0, 0.0, 0.04]),
    (np.nan, [0.0, 0.0, 0.04]),
    (np.inf, [0.0, 0.0, 0.04]),
    (0.09, [np.nan, 0.0, 0.04]),
])
def test_degenerate_fit_raises(monkeypatch, radius, origin):
    monkeypatch.setattr(ep, "_fit_sphere", lambda *a, **k: (radius, np.array(origin)))
    info = _info_with_nan_dig(n_nan=0)
    with pytest.raises(RuntimeError, match="degenerate"):
        ep.fit_sphere_to_headshape(info)
    with pytest.raises(RuntimeError, match="degenerate"):
        ep._check_origin("auto", info)
