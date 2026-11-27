# Architecture notes (revision 2026-11)

Working notes for the planned revision of APICE-Py on `feature/major-update`.
These are requirements and options under discussion, not decisions already
implemented. Update this file when a decision is taken.

## 1. Requirement: provenance of bad channels (BC) and bad times (BT)

Every bad-channel and bad-time mark must keep track of **where it came from**:

- Marks **derived from BCT** (the channel x time artifact matrix) must be
  regenerable at any time, because they change when the derivation parameters
  change (`thresh_bad_channels`, `thresh_bad_times`, `min_bad_time`,
  `mask_time`, `min_good_time`, ...).
- Marks from **other sources** (manual rejection, and possibly others such as
  ICA or external annotations) must be preserved and re-added after every
  regeneration, and must survive export and reload.
- It must be possible to add further sources later.

Principle: store only the **primary** information (BCT plus one layer per
non-derived source), and treat BC and BT as **derived views**:

```
BC = f_BC(BCT, params) | BC_manual | BC_<other sources>
BT = f_BT(BCT, params) | BT_manual | BT_<other sources>
```

On export, the sources must stay distinguishable (for example separate
annotation descriptions for manual and derived bad times, and a separate list
of manual bad channels rather than merging everything into `info['bads']`).

### Current state (as of commit 3a4d49c)

- `BCmanual` exists and `define_bcbt` already computes
  `BC = BCmanual | derived(BCT)`, so manual bad channels survive regeneration
  within a session.
- Export (`RawAPICE.bc_to_bads`) merges BC and `BCmanual` into
  `info['bads']`; on reload `info['bads']` is loaded into BC (not
  `BCmanual`), and `define_bcbt` then overwrites BC from BCT. Manual bad
  channels are therefore **lost on reload**. This is tracked by the strict
  xfail test `tests/test_roundtrip.py::test_raw_roundtrip_bc_not_implied_by_bct`;
  remove the marker when the redesign fixes it.
- There is no `BTmanual`: bad times are always fully derived from BCT.
- `define_bcbt(keep_rejected_previous='bt'|'bc')` only works with
  `bcbt_method='fix'`; with the default `'functional'` it is ignored (with a
  warning since 2026-11). Forced / manual BT and BC belong in this redesign.
- `EpochsAPICE` keeps its masks in sync with MNE selections (epochs[...],
  drop, pick, crop, decimate, resample, add_channels) by overriding
  `_getitem`, `_pick_drop_channels` and the time methods (bug review #11).
  A composition design would replace these overrides by `align_to(inst)`.
- Similar provenance already exists for bad epochs: `rejection_reasons` keeps
  a set of reasons per epoch.

## 2. Options for storing artifact masks alongside MNE objects

Problem: `RawAPICE` / `EpochsAPICE` subclass MNE classes and hold an
`Artifacts` object. Every MNE method that changes data shape (crop, pick,
resample, drop, ...) must be overridden to keep the masks in sync, which is
fragile across MNE versions.

Options considered:

1. **Annotations only.** Store all marks as MNE annotations (channel-specific
   annotations via `ch_names` cover BCT) and convert to matrices when needed.
   Fully native, but frequent conversions and many small annotations for
   sample-level BCT patterns.
2. **Native objects in / out of each step.** Each processing step accepts and
   returns native MNE objects and uses matrices internally.
3. **Composition with alignment by key** (chosen, see the decision below).
   Keep plain `mne.io.Raw` / `mne.Epochs` plus a separate `Artifacts` object
   that records its own channel names, `first_samp`, `sfreq` and epoch
   selection. Functions take and return `(inst, artifacts)`. After any MNE
   operation, `artifacts.align_to(inst)` re-syncs the masks by channel name
   and absolute sample time, so MNE methods need no overriding. Annotations
   (with run-length encoding of BCT) become the export / visualisation
   format; per-epoch information (BE, rejection reasons) maps onto
   `epochs.metadata` and `drop_log`.

**Decision (2026-11-27): option 3**, with the MNE objects always carrying a
copy of the bad marks (section 3). The `Artifacts` object is the source of
truth for the algorithms; MNE sees bad channels and bad times. Prototype it on
one pipeline step before migrating the others.

## 3. Integration with MNE (2026-11-27)

Decided with the user: option 3 (A in the discussion); only bad channels and
bad times are exported to MNE, everything else goes to a sidecar file; manual
edits made in MNE are read back before every APICE step; deleting an APICE
annotation means "this is good". Sections 3–7 were reviewed on 2026-11-27;
the points marked "decided" were settled then, the rest is the agreed plan.

### 3.1 Roles

| Object | Holds | Used by |
|---|---|---|
| `mne.io.Raw` / `mne.Epochs` (plain, no subclass) | data; `info['bads']` = BC; `BAD_*` annotations = BT; stimulus annotations untouched | MNE functions, plotting, manual editing, other toolboxes |
| `Artifacts` | BCT and the provenance layers (section 1), BE and rejection reasons, thresholds (section 4), its own `ch_names`, `sfreq`, `first_samp`, epoch selection, and the snapshot of the last export | APICE detection, correction, rejection, reports |
| Sidecar file | `Artifacts` saved next to the `.fif` | APICE when it reloads a file |

APICE functions take and return `(inst, artifacts)`. Every function starts
with `artifacts.sync_from(inst)` (section 3.4, also re-aligns channels and
times after any MNE operation, replacing today's overrides of MNE methods) and
ends with `artifacts.export_to(inst)` (section 3.2). Users of the full
pipeline do not see this; modular users can call any step on objects they
edited in between.

### 3.2 Export to MNE

- **BC to `info['bads']`**: all bad channels, whatever their source.
- **BT to annotations**, one per bad-time run, description `BAD_apice` and
  `extras={'apice': True, 'source': 'bct' | 'manual' | ..., 'id': ...}`.
  The `bad` prefix makes MNE skip them in epoching (`reject_by_annotation`),
  filtering and ICA fitting, and shows them in `raw.plot()`. `extras` survive
  `.fif` save / reload (checked with MNE 1.13).
- **Not exported: BCT.** Channel-specific annotations (`ch_names`) exist, but
  epoching drops the whole epoch when one overlaps it (checked with MNE 1.13),
  which would reject far too much. BCT stays in `Artifacts` / the sidecar.
- Previous APICE annotations are replaced on each export; other annotations
  are never modified.
- **Epochs**: BE and rejection reasons go to `epochs.metadata` (e.g. columns
  `apice_bad`, `apice_reasons`) while the epochs are only marked, and to
  `drop_log` when they are dropped.

### 3.3 Sidecar file

- Saved next to the `.fif` with a matching name (e.g. `<name>_apice.h5`), and
  loaded automatically when APICE reads the `.fif`.
- Contents: BCT (run-length encoded or packed bits), the provenance layers,
  BE and reasons, thresholds, the configurations used, the APICE version, the
  snapshot of the last export (section 3.4), and identifiers of the data it
  belongs to (`ch_names`, `sfreq`, `first_samp`, `n_times`, file name), so a
  sidecar that does not match is refused.
- **Missing or not matching**: APICE rebuilds a minimal `Artifacts` from
  `info['bads']` and the annotations (APICE annotations recognised by
  `extras['apice']`, others treated as manual) and warns that BCT, thresholds
  and reasons are lost.
- Format: HDF5 via `h5io` or `.npz` + `.json`, both acceptable; to be chosen
  in the prototype.

### 3.4 Reading manual edits back (`sync_from`)

Before every step, the current `info['bads']` and `BAD*` annotations of the MNE
object are compared with the snapshot of the last export:

| Change found in the MNE object | Stored as |
|---|---|
| new bad channel in `info['bads']` | `BC_manual` |
| channel removed from `info['bads']` that APICE had marked | `BC_good_manual` (this channel is good) |
| new annotation starting with `bad` (any case), not from APICE | `BT_manual`; channel-specific ones (`ch_names`) go to a manual BCT layer |
| APICE annotation deleted | `BT_good_manual` over its span |
| APICE annotation shortened or moved | `BT_good_manual` over the removed part, `BT_manual` over the added part |
| other annotations (stimuli, comments) | ignored |

The derived views of section 1 then become

```
BC = (f_BC(BCT, params) & ~BC_good_manual) | BC_manual | BC_<other sources>
BT = (f_BT(BCT, params) & ~BT_good_manual) | BT_manual | BT_<other sources>
```

so manual decisions survive every regeneration and are saved in the sidecar
and, through the export, in the `.fif`. Without a snapshot (sidecar lost),
deletions cannot be detected; additions still can.

Decided (2026-11-27): a "good" override only removes the BT / BC view; BCT
keeps what the detectors found.

## 4. Thresholds as stored objects

Decided in the detection study (iteration 5): the thresholds set by the
artifact detection before correction are reused in the detection after
correction (default), with an option to recompute them; with loops, the last
loop's thresholds are kept. Median/MAD and windowed (time-varying) thresholds
were discarded; Q3 + k·IQR stays.

- **What is stored**, one entry per detector call and channel: detector name
  and a hash of its parameters, channel name, the statistics (Q1, Q3, IQR),
  `k`, the resulting limits, the pipeline step and loop that produced them.
- **Where**: in `Artifacts.thresholds`, saved in the sidecar, so modular use
  (detect, save, edit, reload, correct, detect) reuses them too.
- **Policy**, per detection step (configuration name to be chosen, e.g.
  `thresholds`):
  - `'record'`: compute and store (first detection; with loops, each loop
    overwrites, so the last loop's values stay);
  - `'reuse'`: use the stored values (final detection, default);
  - `'recompute'`: compute again and store (the reset option).
- **Matching**: an entry is reused only for the same detector, parameters and
  channel. When no matching entry exists (e.g. a detector added only to the
  final detection, a channel renamed), the thresholds are recomputed with a
  warning (decided 2026-11-27).
- **Implementation**: detectors ask a threshold provider instead of computing
  the limits inline (the study scripts did this by patching the shared
  threshold function, `detection_study/iter5/thr.py`).

## 5. Drift correction inside the corrections

Each correction that splices segments (Target PCA, segment-wise spline) runs
its own drift / baseline correction after splicing, instead of a separate
high-pass step in the pipeline; its parameters go in that correction's
configuration, e.g.

```json
"baseline": {"method": "highpass", "l_freq": 0.1}
```

with `null` to skip it and room for other methods (e.g. windowed robust
detrending around the corrected samples, as tested in the study). Default: the
0.1 Hz high-pass, as now. With per-channel method-1 splicing (commit 867d99a),
robust detrending added nothing (detection study, diag10).

## 6. Removal of `splice_method='1_legacy_buggy'`

Kept only to compare with the original APICE; it warns when used. Decided
(2026-11-27): remove it once the per-channel splicing is confirmed on the
holdout recordings.

## 7. Order of work

1. `Artifacts` with `align_to`, `export_to` / `sync_from` and the sidecar,
   prototyped on one step (e.g. the first detection) with round-trip tests,
   including the xfail `test_raw_roundtrip_bc_not_implied_by_bct`.
2. Provenance layers and manual overrides (sections 1 and 3.4).
3. Migrate the remaining steps; remove the subclasses' overrides of MNE
   methods.
4. Thresholds store and the frozen-threshold default (section 4).
5. Drift correction inside the corrections (section 5).
6. Validate on the holdout recordings; remove the legacy splicing (section 6).

## 8. Other planned work (from the initial plan)

- Systematic evaluation of detection algorithms on semi-synthetic data with
  known artifact positions (`tests/synthetic.py`) and on public / infant data,
  scored by sample-level precision/recall and downstream ERP quality (SME).
  Done for the development recordings in 2026-11 (detection study,
  iterations 1–5); holdout recordings not used yet.
- Max-change detector: mark only the samples between the window minimum and
  maximum (plus a margin) instead of the whole window.
- Thresholds: freezing, see section 4. Robust statistics within sliding
  windows and median/MAD were tested and discarded (2026-11). Mixture models
  giving per-sample artifact probabilities that can be combined across
  detectors: not started.
- Reporting improvements; detection methods for low-density recordings.
