# Plan: recording boundaries in APICE-Py

Status: proposal, not implemented. Line references are to `feature/architecture`
at 583b099.

## Goal

A boundary is a discontinuity in a continuous Raw: recordings concatenated,
or data removed. The signal on both sides of a boundary is unrelated, so no
operation along time may run across it. In short:

- **Per segment** (between boundaries): every computation along time. This
  covers filtering, detection features (windows, running means, derivatives),
  mask post-processing (masking, short bad / short good segments), bad-segment
  definition for correction, splicing, and drift correction.
- **Whole recording**: thresholds and other distribution statistics (IQR
  limits, z-score SDs, the splicing null distribution, target-PCA
  normalisation and components). These are pooled over all segments.
- **Epochs** crossing a boundary are dropped.

## 1. How boundaries look in MNE (checked with MNE 1.13.2)

| Source | Annotation(s) | Does `raw.filter` respect it? |
|---|---|---|
| `mne.concatenate_raws` / `Raw.append` | `BAD boundary` + `EDGE boundary`, duration 0, at the join | yes |
| `read_raw_eeglab` | `boundary` (EEGLAB boundary event; MNE only warns) | **no** |
| Acquisition skips (some readers) | `BAD_ACQ_SKIP` with a duration | yes (the span is skipped) |
| BrainVision | `New Segment/...` | no |
| `raw.crop` | keeps existing boundaries, adds none | n/a |

- **Filtering:** `raw.filter` and `raw.notch_filter` default to
  `skip_by_annotation=('edge', 'bad_acq_skip')`, matching description prefixes
  case-insensitively. They filter each segment separately. In a test with a
  50 µV step at a join and a 0.5 Hz high-pass, this left nothing at the join;
  filtering across the join left about 25 µV of ringing. EEGLAB's
  `pop_eegfiltnew` does the same split at boundary events. So MNE already has
  the option; APICE only has to make sure every boundary is spelled so that
  MNE recognises it (section 3).
- **No other boundary awareness:** `raw.resample`, `apply_function` and the
  reference functions have no boundary option.
- **Epochs:** `mne.Epochs(reject_by_annotation=True)` drops epochs that
  overlap `BAD boundary`.

## 2. What APICE does today (summary of the code map)

Nothing in `apice/` reads boundary annotations.

- **Filtering:**
  - `Filter` (`filter.py:85`, `:107`) calls `raw.filter` without
    `skip_by_annotation`. So it is already per segment for
    `EDGE boundary`, but not for EEGLAB `boundary`.
  - `ZapLine` (`filter.py:119`) uses fixed 30 s chunks over the whole
    recording. Resampling (`pipeline.py:708-725`) runs across boundaries.
- **Detection** (`artifacts_detection.py`):
  - Features are computed over the whole sample vector. Window helpers
    `define_time_window` (`:1485`) and `interpolate_tw` (`:1448`) span
    discontinuities, and so do `running_mean` (`:417`) and `maxchange`
    (`:1392`).
  - Thresholds (`reject_relative_per_cha` `:1622`, `reject_relative` `:1734`)
    are computed over the whole recording. That is already what we want.
- **Mask post-processing** (`utils.py:130`, `:171`, `:208`, wrappers
  `:254-344`): run-length operations along the full row. They are used by
  `Mask` / `ShortGoodSegments` / `ShortBadSegments` and by `define_bcbt`
  (`artifacts_structure.py:1071-1081`).
- **Correction:**
  - Splicing already loops over `Epoch_I/F`, and confines shifts, trend
    windows and level windows to `[e0, e1)` (`artifacts_correction.py:738`,
    `:294`, `:543`). For Raw, `epoch_if` is a single `[0, n]`
    (`:2039-2042`, `:2532-2569`). **This existing per-epoch structure is the
    natural hook for segments.**
  - Target-PCA segments (`_find_bad_segments_pca` `:899`) and spline blocks
    (`_modify_rej` `:1424`, `_find_segments_change` `:1512`) are defined
    over the whole row.
  - Drift correction uses `Filter` (`:1747`), so it behaves like `Filter`
    above.
- **Epoching:** `artifacts_sync_epochs.segment` (`:275`) and
  `compute_epochs_and_evoked` use `reject_by_annotation=False`, so an epoch
  crossing a boundary is kept.
- **Export / sync:** non-APICE annotations, boundaries included, are kept
  on export. Concatenating after APICE raises `AlignmentError`
  (`artifacts_sync.py:136`), which is correct.

## 3. Design

### 3.1 One canonical spelling, read from annotations

- **New module `apice/boundaries.py`:**
  - `normalize_boundaries(raw, patterns=BOUNDARY_PATTERNS)`. Every
    zero-duration annotation whose description matches a boundary pattern
    (section 5, decision 3) gets the MNE pair `BAD boundary` + `EDGE boundary` at its
    onset, unless the pair is already there. The original annotation is
    kept. After this, MNE's own filter, ICA and Epochs logic respect every
    boundary without extra arguments.
  - `get_segments(raw) -> np.ndarray (n_seg, 2)`: sample `[start, stop)`
    pairs relative to `first_samp`. It reads `EDGE boundary` onsets, and
    `BAD_ACQ_SKIP` spans are removed. It is always derived from the
    annotations, never stored, in line with the provenance rule that derived
    information must be regenerable.
- **When it runs:** `normalize_boundaries` runs in `preprocess_initial_steps`
  and at the start of `preprocess_apice_default`, before any filter.
  `ArtifactsRaw.segments(raw)` is a method that calls `get_segments` (the
  masks object holds no Raw, like `align_to` / `export_to`). It raises
  `AlignmentError` if `raw` and the masks cover different samples. *(Done
  in step 1.)*

### 3.2 Filtering

- **`Filter`:** pass `skip_by_annotation=('edge', 'bad_acq_skip')`
  explicitly, exposed as a parameter, and keep it the pipeline default.
  After 3.1 this covers EEGLAB files too.
- **Padding at segment edges:** `Filter` passes `pad='edge'` (`FILTER_PAD`,
  as EEGLAB `firfilt`). With MNE's default `reflect_limited`, slow drifts in
  the last ~2 s of each segment were inflated (face sub-002, 0.1–40 Hz: RMS
  37.6 µV in the last 2 s vs 28.4 µV mid-segment; 29.4 µV with `edge`) and
  then marked as artifacts (BT within ±2 s of boundaries 8.6 % vs 3.3 %
  without boundaries; 3.2 % with `edge`).
- **`ZapLine`:** chunk within segments (`_chunk_bounds` per segment, with
  the last chunk of a segment merged if it is too short). Line-frequency
  detection by Welch can stay pooled.
- **Resampling:** `resample_by_segment` (section 5, decision 2) replaces
  `raw.resample` in `preprocess_initial_steps`.
- **Drift correction:** inherits from `Filter`, so no extra change.

### 3.3 Detection: features per segment, thresholds global

- **Helper `per_segment(fn, data, segments, **kw)`:** applies a feature
  function to each `data[..., s:e]` and writes the result into a full-length
  output. Detectors call it inside `compute()`.
  - `running_mean`, `maxchange`, the `TimeVariance` std windows,
    `define_time_window` and `interpolate_tw` become segment-local. Windows
    are laid out and interpolated per segment.
  - The window detectors (`CrossElectrodesOutlier`, `Power`, `ChannelCorr`,
    `FlatChannel`) build their windows per segment.
- **Thresholds:** no change. `reject_data`, `thresholds.resolve` and
  `_compute_z_score` already pool all good samples of the recording.
- **Segments shorter than a detector's window:** the window shrinks to the
  segment, and the detector is skipped there below `min_window_fraction`
  (section 5, decision 1).

### 3.4 Mask post-processing per segment

- **Run-length functions** (`utils.py`) get an optional `breaks` argument
  (segment starts). Runs are split at breaks, and dilation in
  `mask_bad_segments_1d` is clipped at segment edges.
- **Consequence:** a short good run at a segment edge is judged on its own,
  i.e. it becomes bad if it is shorter than the limit, even if the other
  side of the boundary is good. Masking never spreads into the next segment.
- **Callers:** `define_bcbt`, the `Mask` / `ShortGood` / `ShortBad` classes,
  and `ArtifactsRaw.*_segments` pass `self.segments`.

### 3.5 Correction per segment

- **Splicing:** set the Raw `epoch_if` to the segment starts instead of
  `[0, n]`. All splicing variants are then confined to segments by their
  existing epoch logic. The adaptive null (`_step_null_sd`) stays pooled.
- **Target PCA:**
  - `_find_bad_segments_pca` splits bad runs at boundaries, using the
    masking from 3.4.
  - Normalisation SD and the PCA itself stay pooled over all segments. They
    are distribution estimates, like thresholds.
- **Segment spline:**
  - `_modify_rej` starts its `min_segment_time` blocks at each segment start.
  - `_find_segments_change` also cuts at boundaries.
  - The interpolation itself is instantaneous, so it needs no change.
- **Drift correction:** per segment through `Filter`.

### 3.6 Epochs

- **`segment` / `compute_epochs_and_evoked`:** drop epochs that overlap a
  boundary, independent of `reject_by_annotation`. Record the reason as
  `"boundary"` in the drop log and keep `BE` consistent.

### 3.7 Configuration

- **Pipeline option** `boundaries="auto"` (default), where the boundary
  patterns are as in 3.1, or `None` to ignore boundaries (today's
  behaviour). Stored with the other parameters so a run is reproducible.
- **Epochs input:** unaffected; epochs are already independent pieces.

## 4. Implementation order

Each step ships with tests. The synthetic fixture is built from two
`SyntheticEEG` recordings joined with `concatenate_raws`, with a level and
variance jump at the join and known artifacts near it.

1. **`boundaries.py`:** `normalize_boundaries`, `get_segments`, the
   `ArtifactsRaw.segments` property.
   - Tests: EEGLAB-style `boundary`, concatenation, `BAD_ACQ_SKIP`, crop,
     `first_samp != 0`.
2. **Filtering and resampling:** explicit `skip_by_annotation` in `Filter`,
   normalisation in the pipelines, ZapLine per segment,
   `resample_by_segment`. *(Done: pipeline option `boundaries='auto'` in
   `preprocess_initial_steps` and `preprocess_apice_default`; segments
   shorter than 1 s are left out of ZapLine.)*
   - Tests: no ringing at the join for an EEGLAB-style boundary; ZapLine
     chunks never cross a boundary.
3. **Mask utilities with `breaks`,** then `define_bcbt` and the
   post-detection classes.
   - Tests: dilation clipped at the boundary; short runs judged per segment.
   - *(Done: `breaks` argument in `apice.utils` mask functions;
     `ArtifactsRaw.breaks` set from the annotations at creation and in
     `steps.prepare` (a change triggers re-deriving BC / BT), not saved in
     the sidecar.)*
4. **Detectors:** the `per_segment` helper, then each detector in turn.
   - Tests: the step at the join is not detected; artifact detection near
     the join matches detection in the separate recordings; thresholds equal
     the whole-recording thresholds.
   - *(Done: `_per_segment` in `artifacts_detection.py` runs each
     detector's feature function on a view of each segment (no copy) and
     stitches the results; z-score / reference and thresholds stay on the
     whole recording. Segments shorter than
     `apice.boundaries.MIN_WINDOW_FRACTION` (0.5) of the detector window
     get NaN features: no marks, left out of the thresholds.)*
5. **Correction:** `epoch_if` from segments, target-PCA segments, spline
   blocks.
   - Tests: no spliced offset propagates across the join; corrected data
     on each side equal the correction of that part alone, up to the pooled
     statistics.
   - *(Done: `_segment_bounds(raw, n)` gives the parts from
     `raw.artifacts.breaks`. Target PCA searches bad runs per part (masking
     clipped) and splices with the parts as `epoch_if`; normalisation and
     the PCA stay pooled. Segment spline: `_modify_rej` blocks restart at
     each part and runs are judged per part, `_find_segments_change` cuts
     at boundaries, splicing uses the parts. Drift correction goes through
     `Filter`, so per part with edge padding.)*
6. **Epochs:** drop boundary-crossing epochs.
   - Test: an epoch over the join is dropped and logged.
   - *(Done in `artifacts_sync_epochs.segment`, used by
     `compute_epochs_and_evoked`: epochs whose samples include both sides of
     a boundary are dropped before the masks are copied, with the drop-log
     reason `"boundary"`, whatever `reject_by_annotation`.)*
7. **Pipeline:** `boundaries="auto"` default, docs (`docs/pipeline.md`,
   README), smoke test on a concatenated recording.
   - *(Done: `boundaries` also in `run_preprocessing`; `docs/pipeline.md`
     §1.7; README "What's new"; `read_raw_apice` derives `breaks` from the
     annotations; slow smoke test with two recordings joined by `boundary`
     through `run_preprocessing` and `run_segmentation`.)*
8. **Real-data check:** ds002718 sub-002 (EEGLAB, 6 runs joined by
   `boundary` events) through `preprocess_apice_default`. Compare masks and
   corrected data near boundaries with and without `boundaries="auto"`.
   - *(Done, 2026-12-03: initial steps 0.1–100 Hz + ZapLine 50 Hz, then
     `preprocess_apice_default` (0.1–40 Hz), 16 min per run. Same bad
     channels (EEG002, EEG004). Within ±2 s of the 5 boundaries:*

     | | `'auto'` | `None` |
     |---|---|---|
     | Bad times (BT) | 0 % | 3.2 % |
     | Bad channel-time (BCT, good channels) | 0.9 % | 5.6 % |
     | Corrected (CCT) | 11.2 % | 10.2 % |
     | RMS last / first 2 s of each run (mid-run 20.6 µV) | 22.1 / 18.5 µV | 43.1 / 42.7 µV |

     *Elsewhere BT is 0.6 % in both. With `None` the filters spread each
     jump over the neighbouring seconds, which are then marked; with
     `'auto'` the jump stays a one-sample step (6.8 µV vs 1.7 µV typical).
     The data more than 30 s from any boundary also differ (RMS 8 µV, data
     23 µV), consistent with splicing offsets that now restart at each run
     and the per-run drift correction; not examined further. No face epoch
     spans a boundary in this recording (1474 epochs either way).)*

## 5. Decisions

1. **Segments shorter than a detector window.** This should be rare, mostly
   for the bad-channel detectors with long windows.
   - The window is shortened to the segment length.
   - If that is below a minimum fraction of the detector's window
     (`min_window_fraction`, default 0.5), the detector is not run on that
     segment, so it adds no marks there.
2. **Resampling: reuse MNE, split at boundaries.**
   - `raw.resample` already resamples each concatenated part separately. It
     loops over the internal `_raw_lengths`, i.e. the pieces joined by
     `concatenate_raws` in the current session. It ignores annotations, so
     it does not split at EEGLAB `boundary` events, nor after a
     concatenated file is saved and reloaded (one piece).
   - EEGLAB's `pop_resample` resamples each boundary-delimited segment
     separately.
   - APICE: `resample_by_segment(raw, sfreq)` crops the Raw at the segments
     from `get_segments`, calls `raw.resample` on each piece, and joins them
     with `mne.concatenate_raws`, which re-adds the boundary pair. Duplicate
     boundary annotations at the joins are removed. With no boundaries, it
     is a plain `raw.resample`.
3. **Boundary patterns:** one module-level variable,
   `BOUNDARY_PATTERNS`, overridable via the pipeline option. It holds every
   description, exact string or pattern, that is treated as a boundary and
   converted to the MNE pair. Defaults: `boundary`, `EDGE boundary`,
   `BAD boundary`, `New Segment*`. A `New Segment` at sample 0 is ignored.
4. **Target-PCA components and normalisation:** pooled over the recording.
