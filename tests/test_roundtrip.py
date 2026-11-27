"""MNE object + artifacts -> disk -> MNE object + artifacts must preserve the masks.

The masks are compared as plain boolean arrays (BCT, BC, BT, CCT and, for
epochs, BE) through the ``masks`` helper. Files of the former RawAPICE /
EpochsAPICE format (annotations ``artifact`` / ``corrected`` / ``badtime``;
``-artifacts.csv``) are still read without loss.
"""

import mne
import numpy as np
import pandas as pd
import pytest

from apice.artifacts_structure import ArtifactsRaw
from apice.steps import read_epochs_apice, read_raw_apice, save_epochs_apice, save_raw_apice
from conftest import quiet
from synthetic import SyntheticEEG

RAW_KEYS = ("BCT", "BC", "BT", "CCT")
EPOCH_KEYS = ("BCT", "BC", "BT", "CCT", "BE")


def masks(art, keys):
    out = {}
    for k in keys:
        a = np.asarray(getattr(art, k), dtype=bool)
        out[k] = a.ravel() if k == "BE" else a
    return out


def assert_masks_equal(a, b):
    assert a.keys() == b.keys()
    for k in a:
        assert a[k].shape == b[k].shape, k
        diff = np.argwhere(a[k] != b[k])
        assert diff.size == 0, f"{k}: {len(diff)} entries differ, first {diff[:5].tolist()}"


def _raw_with_masks(first_samp=0, seed=0):
    s = SyntheticEEG(32, duration=20, seed=seed, first_samp=first_samp)
    s.add_glitch(["Cz"], onset="start", duration=0.05)          # touches sample 0
    s.add_motion("O1", onset=5.0, duration=1.3)
    s.add_glitch(["Fz", "F4"], onset=7.123, duration=0.017)     # odd sample counts
    s.add_motion("Pz", onset="end", duration=0.8)               # touches last sample
    s.add_flat("T8")                                            # whole channel -> BC
    raw, truth = s.build()
    raw.load_data()
    art = quiet(ArtifactsRaw.from_raw, raw)
    art.BCT[:] = truth.mask
    art.BCT[:, 2500:2600] = True                                # all channels -> BT
    cct = np.zeros_like(truth.mask)
    cct[[1, 2], 1000:1111] = True
    cct[5, -10:] = True
    art.CCT[:] = cct
    quiet(art.define_bcbt)
    assert art.BT.any() and art.BC.any()
    return raw, art


@pytest.mark.parametrize("first_samp", [0, 1234])
def test_raw_roundtrip(tmp_path, first_samp):
    raw, art = _raw_with_masks(first_samp)
    expected = masks(art, RAW_KEYS)
    fname = tmp_path / "x-preproc-raw.fif"
    quiet(save_raw_apice, raw, art, fname)
    raw2, art2 = quiet(read_raw_apice, fname)
    assert_masks_equal(expected, masks(art2, RAW_KEYS))
    np.testing.assert_allclose(raw2.get_data(), raw.get_data(), rtol=1e-6, atol=1e-12)


def test_raw_roundtrip_twice_is_stable(tmp_path):
    raw, art = _raw_with_masks()
    expected = masks(art, RAW_KEYS)
    for i in range(2):
        fname = tmp_path / f"x{i}_raw.fif"
        quiet(save_raw_apice, raw, art, fname)
        raw, art = quiet(read_raw_apice, fname)
    assert_masks_equal(expected, masks(art, RAW_KEYS))


def test_raw_roundtrip_bc_not_implied_by_bct(tmp_path):
    """A bad channel not implied by BCT (manual) survives saving, reloading and
    re-deriving BC (it was lost with the former RawAPICE export / reload)."""
    raw, art = _raw_with_masks()
    art.BCmanual[7] = True
    quiet(art.define_bcbt)
    expected = masks(art, RAW_KEYS)
    assert expected["BC"][7, 0]
    fname = tmp_path / "x_raw.fif"
    quiet(save_raw_apice, raw, art, fname)
    raw2, art2 = quiet(read_raw_apice, fname)
    quiet(art2.define_bcbt)
    assert_masks_equal(expected, masks(art2, RAW_KEYS))


def test_raw_former_format_is_converted(tmp_path):
    """A .fif of the former RawAPICE.export: BCT as channel annotations
    'artifact', CCT as 'corrected', BT as 'badtime', BC in info['bads']."""
    raw, art = _raw_with_masks()
    from apice.utils import get_onset_and_duration
    onset, dur, desc, chs = [], [], [], []
    for name, m in (("artifact", art.BCT), ("corrected", art.CCT)):
        for c in range(len(raw.ch_names)):
            o, d = get_onset_and_duration(np.asarray(m[c], int), raw.times)
            onset += list(o + raw.first_time); dur += list(d)
            desc += [name] * len(o); chs += [(raw.ch_names[c],)] * len(o)
    o, d = get_onset_and_duration(np.asarray(art.BT, int)[0], raw.times)
    onset += list(o + raw.first_time); dur += list(d); desc += ["badtime"] * len(o); chs += [()] * len(o)
    old = raw.copy()
    old.set_annotations(mne.Annotations(onset, dur, desc, orig_time=raw.info["meas_date"], ch_names=chs))
    old.info["bads"] = [c for c, b in zip(raw.ch_names, np.asarray(art.BC).ravel()) if b]
    fname = tmp_path / "old-preproc-raw.fif"
    old.save(fname, verbose="ERROR")
    raw2, art2 = quiet(read_raw_apice, fname)
    np.testing.assert_array_equal(np.asarray(art2.BCT, bool), np.asarray(art.BCT, bool))
    np.testing.assert_array_equal(np.asarray(art2.CCT, bool), np.asarray(art.CCT, bool))
    quiet(art2.define_bcbt)
    np.testing.assert_array_equal(np.asarray(art2.BT, bool), np.asarray(art.BT, bool))
    assert not {"artifact", "corrected", "badtime"} & set(raw2.annotations.description)


# ---------------------------------------------------------------- epochs
def _epochs_with_masks():
    raw, art = _raw_with_masks()
    sf = raw.info["sfreq"]
    onsets = np.arange(1.0, 19.0, 1.5)
    events = np.c_[(onsets * sf).astype(int) + raw.first_samp, np.zeros(len(onsets), int),
                   np.tile([1, 2], len(onsets))[:len(onsets)]]
    ep, eart = quiet(art.segment, raw, events, {"a": 1, "b": 2}, tmin=-0.2, tmax=0.8, baseline=None,
                     preload=True, verbose="ERROR")
    rng = np.random.default_rng(0)
    eart.BCT[3, 4, 10:60] = True
    eart.BC[5, 9, 0] = True
    eart.BT[6, 0, 100:140] = True
    eart.CCT[2, rng.integers(0, 32, 5), 20:30] = True
    quiet(eart.define_bad_epochs_manual, ep, [i in (1, 4) for i in range(len(ep))],
          rejection_reason="manual", keeppre=False)
    return ep, eart


def test_epochs_masks_transferred_from_raw():
    raw, art = _raw_with_masks()
    sf = raw.info["sfreq"]
    events = np.array([[int(5.5 * sf), 0, 1]])
    ep, eart = quiet(art.segment, raw, events, {"a": 1}, tmin=-0.2, tmax=0.8, baseline=None,
                     preload=True, verbose="ERROR")
    start = events[0, 0] - int(0.2 * sf)
    n = len(ep.times)
    np.testing.assert_array_equal(eart.BCT[0], art.BCT[:, start:start + n])
    np.testing.assert_array_equal(eart.CCT[0], art.CCT[:, start:start + n])


def test_epochs_roundtrip(tmp_path):
    ep, eart = _epochs_with_masks()
    expected = masks(eart, EPOCH_KEYS)
    reasons = [set(x) for x in eart.rejection_reasons]
    fname = tmp_path / "x-epo.fif"
    quiet(save_epochs_apice, ep, eart, fname)
    ep2, art2 = quiet(read_epochs_apice, fname)
    assert_masks_equal(expected, masks(art2, EPOCH_KEYS))
    assert [set(x) for x in art2.rejection_reasons] == reasons
    np.testing.assert_allclose(ep2.get_data(), ep.get_data(), rtol=1e-6, atol=1e-12)


def test_epochs_former_csv_format_is_converted(tmp_path):
    """Epochs of the former EpochsAPICE.export with their -artifacts.csv."""
    ep, eart = _epochs_with_masks()
    from apice.utils import get_onset_and_duration
    rows = []
    for name, m in (("artifact", eart.BCT), ("corrected", eart.CCT)):
        for k in range(len(ep)):
            for c in range(len(ep.ch_names)):
                o, d = get_onset_and_duration(np.asarray(m[k, c], int), ep.times)
                rows += [dict(epoch=k, ch_names=ep.ch_names[c], description=name, onset=a, duration=b,
                              reason=pd.NA) for a, b in zip(o, d)]
    for k in range(len(ep)):
        o, d = get_onset_and_duration(np.asarray(eart.BT[k, 0], int), ep.times)
        rows += [dict(epoch=k, ch_names=pd.NA, description="badtime", onset=a, duration=b, reason=pd.NA)
                 for a, b in zip(o, d)]
        rows += [dict(epoch=k, ch_names=ep.ch_names[c], description="badchannel", onset=np.nan,
                      duration=np.nan, reason=pd.NA) for c in np.where(np.asarray(eart.BC)[k, :, 0])[0]]
        if eart.BE[k]:
            rows.append(dict(epoch=k, ch_names=pd.NA, description="badepoch", onset=np.nan, duration=np.nan,
                             reason=";".join(sorted(eart.rejection_reasons[k]))))
    fname = tmp_path / "old-epo.fif"
    plain = ep.copy()
    plain.metadata = None
    plain.save(fname, verbose="ERROR")
    pd.DataFrame(rows).to_csv(tmp_path / "old-epo-artifacts.csv", index=False)
    ep2, art2 = quiet(read_epochs_apice, fname)
    assert_masks_equal(masks(eart, EPOCH_KEYS), masks(art2, EPOCH_KEYS))
    assert art2.rejection_reasons == eart.rejection_reasons
    assert ep2.metadata["apice_bad"].tolist() == np.asarray(eart.BE, bool).tolist()
