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
bad times are exported to MNE, everything else goes to a sidecar file; before
every APICE step, APICE checks which of its own marks were removed (deleting
an APICE annotation means "this is good") and, when asked, incorporates
annotations it did not generate (section 3.4). Sections 3–7 were reviewed on 2026-11-27;
the points marked "decided" were settled then, the rest is the agreed plan.

### 3.1 Roles

| Object | Holds | Used by |
|---|---|---|
| `mne.io.Raw` / `mne.Epochs` (plain, no subclass) | data; `info['bads']` = BC; `BAD_*` annotations = BT; stimulus annotations untouched | MNE functions, plotting, manual editing, other toolboxes |
| `Artifacts` | BCT and the provenance layers (section 1), BE and rejection reasons, thresholds (section 4), its own `ch_names`, `sfreq`, `first_samp`, epoch selection, and the snapshot of the last export | APICE detection, correction, rejection, reports |
| Sidecar file | `Artifacts` saved next to the `.fif` | APICE when it reloads a file |

APICE functions take and return `(inst, artifacts)`. Every function starts
with `artifacts.align_to(inst)` (re-aligns channels and times after any MNE
operation, replacing today's overrides of MNE methods) and
`artifacts.sync_from(inst)` (section 3.4), and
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

- Saved next to the `.fif` with a matching name (`<name>-apice.npz`, see 3.5), and
  loaded automatically when APICE reads the `.fif`.
- Contents: BCT (run-length encoded or packed bits), the provenance layers,
  BE and reasons, thresholds, the configurations used, the APICE version, the
  snapshot of the last export (section 3.4), and identifiers of the data it
  belongs to (`ch_names`, `sfreq`, `first_samp`, `n_times`, file name), so a
  sidecar that does not match is refused.
- **Missing or not matching**: APICE rebuilds a minimal `Artifacts` from
  `info['bads']` and its own annotations (recognised by `extras['apice']`)
  and warns that BCT, thresholds and reasons are lost (see 3.5).
- Format: `.npz` with packed bits and JSON metadata (chosen in the prototype;
  HDF5 was also acceptable).
- Decided (2026-11-27): **the sidecar is the preferred storage.** A second,
  optional way saves everything in the `.fif` alone (to implement): the
  channel-level masks as channel-specific annotations with labels that do not
  start with `bad` (e.g. `APICE_bct`, `APICE_cct`, layer in `extras`), so MNE
  keeps them but does not reject on them; thresholds and parameters as JSON in
  the `extras` of one annotation. Caveat: many annotations (larger files,
  slower plotting). On reading:

  | Found | Result |
  |---|---|
  | `.fif` + sidecar | everything restored |
  | `.fif` with the full APICE annotations | everything restored |
  | `.fif` with only bad channels / bad-time annotations | rebuilt from them, with a **warning** that the channel-level masks, thresholds and the rest are lost |
  | recording not processed by APICE | normal start, no warning |

### 3.4 Changes made in MNE between steps

Decided (2026-11-27, revised the same day): APICE must be able to (1)
incorporate annotations it did not generate and (2) check whether marks it
generated were removed. Nothing else is read from the annotations.

**(2) APICE's own marks** (`sync_from`, before every step). The current
`info['bads']` and the APICE annotations (recognised by `extras['apice']`, not
by name) are compared with the snapshot of the last export:

| Change found in the MNE object | Stored as |
|---|---|
| `BAD_apice` annotation deleted | `BTgood` ("this is good") over its span |
| `BAD_apice` annotation shortened or moved | `BTgood` over the removed part; the added part is incorporated as manual |
| channel removed from `info['bads']` | `BCgood`, or out of `BCmanual` if it was a manual bad channel |
| channel added to `info['bads']` | `BCmanual` |

**(1) Other annotations** (`incorporate_annotations(raw, pattern,
source='manual', remove=False)`, called explicitly or through the
`incorporate=` argument of a step). The annotations whose description matches
`pattern` (shell-style, case insensitive, e.g. `'BAD_manual*'`, `'rater1_*'`)
are added to BCT: whole-channel annotations on all channels, channel-specific
ones on their channels; the marks are also recorded in
`art.incorporated[source]` (provenance, saved in the sidecar). With
`remove=True` the annotations are deleted from the Raw and APICE exports the
resulting bad times itself as `BAD_apice`. Whether the description starts
with `bad` is the user's choice: MNE rejects on such annotations while they
stay in the Raw (and on channel-specific ones over all channels, see 3.5).
Annotations that match no pattern are ignored by APICE; `sync_from` prints a
note when some of them start with `bad`. Incorporation is one-way: deleting a
kept annotation later does not undo it (delete the resulting `BAD_apice`
annotation or edit `info['bads']` instead).

The derived views of section 1 become

```
BC = (f_BC(BCT, params) & ~BCgood) | BCmanual
BT = f_BT(BCT, params) & ~BTgood
```

(incorporated marks are part of BCT), so the user's decisions survive every
regeneration and are saved in the sidecar.

Decided (2026-11-27): a "good" override only removes the BT / BC view; BCT
keeps what the detectors found.

Decided (2026-11-27): when the MNE object was changed between steps, the
artifacts are realigned if possible (channels by name, time by absolute
sample or by time after resampling) and an error is raised otherwise.

### 3.5 Status: step 1 prototype (2026-11-27, branch `feature/architecture`)

Implemented for continuous data (`ArtifactsRaw`); `RawAPICE`, `EpochsAPICE`
and the pipeline are unchanged.

- `apice/artifacts_sync.py`: `align`, `export`, `sync`, `incorporate`,
  `from_mne`, `save` / `read` (sidecar), `apice_marks`,
  `unread_bad_annotations`; `AlignmentError`.
- `ArtifactsRaw` keeps its own `ch_names`, `first_samp`, `sfreq` and
  `n_samples`, the layers `BCmanual`, `BCgood`, `BTgood`, `incorporated`
  (dict by source), the export snapshot and an empty `thresholds` (step 4);
  methods `align_to`, `export_to`, `sync_from`, `incorporate_annotations`,
  `save`. `define_bcbt` applies the formulas above after deriving BC / BT (so
  `RawAPICE`, whose layers are empty, behaves as before).
- `apice/steps.py`: `prepare`, `read_raw_apice`, `save_raw_apice` and all
  raw steps as `step(raw, artifacts=None, cfg=None, ..., incorporate=None)
  -> (raw, artifacts)`: `detect_bad_channels`, `detect_glitches`,
  `detect_artifacts`, `correct_target_pca`, `correct_spline_segments`,
  `correct_spline_channels`. The existing detectors and corrections run
  unchanged on a plain Raw (they only use `_data`, `info`, `times`,
  `get_data`, `copy` and `artifacts`, attached during the step; the
  corrections now call `utils.get_data_size(raw)` instead of the RawAPICE
  method). Running the six steps gives exactly the same data and masks as
  `RawAPICE` (test). Each step is appended to `art.history` (step,
  configuration, APICE version, time), saved in the sidecar.
- Realignment: dropped / picked / reordered / added channels, crop, resample
  (a new sample is bad if any old sample in its span was bad). Errors: channels
  both removed and added (possible rename); data beyond the masks' time range
  (e.g. concatenated).
- Sidecar: `<name>-apice.npz` (packed bits + JSON metadata, no extra
  dependency; `<name>` = the `.fif` name without extension). A sidecar that
  cannot be realigned to the `.fif` is ignored with a warning. Without it:
  `info['bads']` -> `BCmanual`; `BAD_apice` annotations kept as bad on all
  channels (BCT) and re-derived, with a warning that the channel-level masks
  and the rest are lost; legacy `RawAPICE.export` labels (`artifact`,
  `corrected`, `badtime`) converted (no loss). A recording APICE has not
  processed needs no sidecar (no warning).
- Not yet: the `.fif`-only storage (3.3).
- Tests: `tests/test_artifacts_sync.py` (25 tests).

Found while testing:

- **MNE skips a channel-specific bad annotation on all channels**
  (`get_data(reject_by_annotation=...)`, epoching). This is why APICE does
  not export BCT, and why incorporating with `remove=True` (or names not
  starting with `bad`) is recommended for channel-specific marks.
- Detection changes the data at rounding level (relative 1e-16), in
  `RawAPICE` too (detectors subtract and add back); not a real change.

### 3.6 Epochs and the methods of the Artifacts objects (2026-11-27)

Decided: the processing and plotting methods of `RawAPICE` / `EpochsAPICE`
become methods of `ArtifactsRaw` / `ArtifactsEpochs` that take the MNE object
(`art.detect_artifacts(raw)`, `eart.define_bad_epochs(epochs)`); the methods
that only kept the masks in step with MNE operations are replaced by
`align_to`, and those moving marks to / from MNE or disk by `export_to`,
`sync_from`, `incorporate_annotations` and the sidecar.

```python
raw = mne.io.read_raw_fif(f, preload=True)
art = ArtifactsRaw.from_raw(raw)             # or: raw, art = read_raw_apice(f)
art.detect_bad_channels(raw)
art.correct_target_pca(raw)
art.detect_artifacts(raw, incorporate=dict(pattern="rater_*", remove=True))
epochs, eart = art.segment(raw, events, event_id, tmin=-0.2, tmax=0.8, baseline=None)
eart.define_bad_epochs(epochs)
eart.remove_bad_epochs(epochs)               # or epochs.drop(...): realigned at the next call
eart.plot_rejection_summary()
save_epochs_apice(epochs, eart, "sub-01-epo.fif")
```

Each method realigns, reads back the user's changes, runs, re-derives BC / BT
(detection, correction) and exports, changing the MNE object in place;
`segment` returns new epochs and their artifacts. The steps are also
available as functions in `apice.steps` (`step(inst, artifacts, ...)`).

Implemented:

- `apice/epochs_rejection.py`: the bad-epoch criteria (`define_bad_epochs`,
  `_artifacts`, `_dist`, `_gfp`, `_manual`), `epochs_to_remove`,
  `deal_with_reference_channels`, `plot_rejection_summary`,
  `plot_percentage_of_bad_data_across_sensors`, as functions of
  `(epochs, artifacts)`, moved unchanged from `EpochsAPICE`, which now calls
  them (no change of behaviour; existing tests pass).
- `apice/artifacts_sync_epochs.py`:
  - identity: `ch_names`, `sfreq`, times and `selection` (indices of the
    original events), so epochs are matched after `epochs[...]`, `drop`,
    `equalize_event_counts`;
  - `align`: epochs by `selection`, channels by name, crop / decimate /
    resample (existing `ArtifactsEpochs._select_*`); `AlignmentError` for
    epochs not in the masks, renamed channels, times beyond the masks;
  - `export`: `info['bads']` = channels bad in every epoch plus manual bad
    channels; bad epochs and reasons to `metadata['apice_bad']` /
    `metadata['apice_reasons']` (BCT, BT, per-epoch BC stay in the sidecar);
  - `sync`: `info['bads']` edits (`BCmanual` / `BCgood`); `apice_bad`
    switched by the user (`BEgood` / `BEmanual`, reason `manual`). The user's
    decisions survive re-running the criteria: the bad epochs are
    `(BE & ~BEgood) | BEmanual` (`art.bad_epochs()`), used for the export and
    by `remove_bad_epochs`;
  - `segment`: as `RawAPICE.segment_continuous_data`, with
    `reject_by_annotation=False` by default (otherwise MNE drops the epochs
    overlapping `BAD_apice` bad times at epoching; APICE marks them and
    `define_bad_epochs` rejects them with a reason);
  - sidecar `<name>-apice.npz` (e.g. `x-epo-apice.npz`); without it, epochs
    are rebuilt from `info['bads']` and the metadata columns (warning when
    they show an APICE output); files of `EpochsAPICE.export`
    (`-artifacts.csv`) are read without loss.
- `ArtifactsRaw`: `from_raw`, `detect_*`, `correct_*`,
  `deal_with_reference_channels`, `segment`,
  `plot_percentage_of_bad_data_across_sensors`.
- `ArtifactsEpochs`: `from_epochs`, `align_to`, `export_to`, `sync_from`,
  `save`, `bad_epochs`, `detect_*`, `correct_*`,
  `deal_with_reference_channels`, `normalize`, `define_bad_epochs*`,
  `remove_bad_epochs`, `plot_rejection_summary`,
  `plot_percentage_of_bad_data_across_sensors` (the other plots already were
  methods). `define_bcbt` applies `BCgood` / `BCmanual`.
- Fixed `utils.get_data_size` for plain MNE epochs (it read `n_times`, which
  Epochs do not have; only `EpochsAPICE` worked).
- Tests: `tests/test_artifacts_sync_epochs.py` (9): detection, segmentation,
  bad epochs and removal give the same masks, reasons, selection and data as
  `RawAPICE` / `EpochsAPICE`; user changes; alignment and its errors;
  sidecar round trip; no sidecar; legacy `EpochsAPICE` files; normalize and
  plots.

### 3.7 Pipeline on plain MNE objects (2026-11-27)

`preprocess_apice_default`, `segment_default_pipeline`,
`compute_epochs_and_evoked`, `run_preprocessing` and `run_segmentation` use
plain MNE objects and the Artifacts methods:

- they return the data and its artifacts as pairs: `raw, artifacts, summary,
  report`; `epochs, artifacts, evokeds, summary, report`;
  `compute_epochs_and_evoked` returns `epochs, artifacts, evokeds, summary`;
- `preprocess_apice_default` works on a copy of the Raw (as `RawAPICE` did);
  a `RawAPICE` / `EpochsAPICE` input is converted;
- outputs: `.fif` with `info['bads']` and `BAD_apice` annotations (epochs:
  `apice_bad` / `apice_reasons` metadata) plus the sidecar; `run_segmentation`
  reads them with `read_raw_apice` (former outputs converted);
- the summaries take the artifacts as an argument (`add_to_summary(...,
  artifacts=)`); the splicing statistics are saved in the sidecar;
- a step re-derives BC / BT before running only when something changed
  (new artifacts, realignment, user changes, incorporated annotations), as
  `RawAPICE` did (which never re-derived before a step).

Check: the old (`RawAPICE` / `EpochsAPICE`, commit 25e1187) and the new
pipeline, run on the same synthetic recording (60 s, 32 channels, flat
channel, glitches, motion, blinks, 33 events), give identical data, BCT, BC,
BT, CCT, epoch masks, bad epochs, selection, rejection reasons, evoked
responses and summary tables. The smoke test now also runs `run_segmentation`
on the preprocessed output.

Not changed: reports also show the `BAD_apice` annotations, and the PSD of the
report excludes the bad times (`compute_psd` skips `BAD_*` annotations; with
`RawAPICE` the bad times were included).

Not yet done (later steps): incorporating annotations into epochs; thresholds
(section 4); the `.fif`-only storage; marking
bad epochs from the epochs plot.

### 3.8 RawAPICE / EpochsAPICE removed (2026-11-27)

`apice/data_structures.py` (`RawAPICE`, `EpochsAPICE`, `normalize_epochs`)
and `apice.io.load_rawapice` / `load_epochapice` are removed;
`normalize_epochs` moved to `apice/epochs_rejection.py`. ICA marks the bad
data before fitting with `ArtifactsRaw.detect_artifacts` (bad times exported as
`BAD_apice` annotations instead of `badtime`; both are skipped by MNE).
Files written by the former classes are still read: the Raw annotations
`artifact` / `corrected` / `badtime` by `ArtifactsRaw.from_raw`, the epochs
`-artifacts.csv` by `artifacts_sync_epochs.read_legacy_csv` (both through
`read_raw_apice` / `read_epochs_apice`). The package exports `ArtifactsRaw`,
`ArtifactsEpochs`, `read_*_apice`, `save_*_apice`, `run_preprocessing`,
`run_segmentation`, `compute_sme`.

Tests: objects with their artifacts attached (`conftest.attach_artifacts`)
for detectors, corrections and internal functions; `conftest.step` runs an
Artifacts method on them; `conftest.reference_step` (detectors or correction
class, then `define_bcbt`, as the former methods did) is the reference for
the Artifacts steps. The former xfail
`test_raw_roundtrip_bc_not_implied_by_bct` now passes (manual bad channels
survive saving and reloading). Not updated: `apice_tutorial.ipynb` and the
example outputs in `test_data/` (former format, still readable).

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

### 4.1 Status (2026-11-27, branch `feature/architecture`)

Implemented as planned:

- `apice/thresholds.py`: `detector_key` (key `<group>/<name>[/<part>]`,
  detector class, hash of its parameters) and `resolve`, called by
  `reject_relative_per_cha` and `reject_relative` with the freshly computed
  limits; the six relative calls in the detectors pass their key
  (`Amplitude`, the fast / diff parts of the glitch detector, `Variance`,
  `MaxChange`, `outliers_all` correlation). Absolute thresholds are not
  stored.
- `art.threshold_mode` is set only during a detection step: `None` (original
  behaviour, `RawAPICE`), `'record'` / `'recompute'` (compute, store; each
  call overwrites, so with loops the last loop's limits stay), `'reuse'`
  (stored limits; recomputed with a warning when the key, the parameter hash
  or the rule do not match, and per channel for channels without a stored
  limit).
- Detection steps and methods take `thresholds='record'` (default);
  `preprocess_apice_default` / `run_preprocessing` take
  `thresholds_after_correction='reuse'` (default) or `'recompute'`; the mode
  is recorded in the history. Entries are saved in the sidecar.
- Recording does not change any detection (tests); the pipeline with
  `'reuse'` marks a subset of what `'recompute'` marks after correction.
- `tests/test_thresholds.py` (7 tests).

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

### 5.1 Status (2026-11-27, branch `feature/architecture`)

Implemented: `baseline` in the Target PCA and segment-wise spline
configurations (`TargetPCA`, `SegmentSphericalSplineInterpolation`,
`standard_conf`, default JSON files), checked by
`artifacts_correction.check_baseline`; methods: `'highpass'` (`l_freq`,
optional `n_jobs`), `None`. It runs after the correction and its splicing,
only on continuous data (a 0.1 Hz high-pass on short epochs is not
meaningful, and epochs excluded from the correction would be filtered too)
and only if something was corrected. `preprocess_apice_default` no longer
filters after these corrections; with the default configurations, or ones
without a `baseline` entry, it sets the high-pass to its `l_freq` and
`n_jobs`, as before. The pipeline gives identical results to the previous
commit (same synthetic recording as in 3.7). Direct calls of the corrections
(`art.correct_target_pca(raw)`, `RawAPICE.correct_*`) now include the
high-pass by default; `baseline=None` gives the former behaviour. Other
methods (e.g. windowed robust detrending around the corrected samples) can be
added as further `method` values.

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
