
import numpy as np
import pandas as pd
import sys
from pathlib import Path

import mne
from mne import BaseEpochs



# %% CLASSES DEFINITIONS
class Summary():
    """Base helper for CSV-backed processing summaries.

    Parameters
    ----------
    output_folder : str | pathlib.Path
        Directory where the summary CSV will be stored.
    output_file : str
        Summary filename.
    columns : list of str, default=['file_id', 'step', 'length', 'corrected_data', 'bad_data', 'bad_channels', 'bad_times']
        Columns used when initializing a new summary dataframe.
    try_loading : bool, default=True
        If True, load an existing summary file when present.
    """

    def __init__(self, 
                 output_folder,
                 output_file,
                 columns=['file_id', 'step', 'length', 'corrected_data', 'bad_data', 'bad_channels', 'bad_times'],
                 try_loading=True):
        
        if 'file_id' not in columns or 'step' not in columns:
            raise ValueError("Columns must include 'file_id' and 'step'")
        
        self.output_folder = Path(output_folder)
        self.output_file = output_file
        self.output_full_path = self.output_folder / output_file
        if try_loading and self.output_full_path.exists():
            self.load()
        else:
            self.summary_df = pd.DataFrame(columns=columns)
        
    def load(self):
        """Load summary data from disk if the CSV exists.

        Returns
        -------
        None
        """
        if self.output_full_path.exists():
            self.summary_df = pd.read_csv(self.output_full_path)
        else:
            print(f"File {self.output_full_path} does not exist. Summary could not be loaded.")

    def save(self):
        """Persist the current summary dataframe to disk.

        Returns
        -------
        None
        """
        self.output_folder.mkdir(parents=True, exist_ok=True)
        self.summary_df.to_csv(self.output_full_path, index=False)
    
    def remove_file_from_summary(self, file_id):
        """Remove all rows associated with one file identifier.

        Parameters
        ----------
        file_id : str
            File identifier to remove.

        Returns
        -------
        None
        """
        self.summary_df = self.summary_df[self.summary_df['file_id'] != file_id]

    def remove_file_step_from_summary(self, file_id, step):
        """Remove rows associated with a specific file and step.

        Parameters
        ----------
        file_id : str
            File identifier to filter.
        step : str
            Processing step label to remove.

        Returns
        -------
        None
        """
        self.summary_df = self.summary_df[~((self.summary_df['file_id'] == file_id) & (self.summary_df['step'] == step))]


class SummaryPreprocessing(Summary):
    """Summary table specialized for continuous preprocessing outputs."""

    def __init__(self, 
                 output_folder, 
                 file_name,
                 file_id=None,
                 outputfile_subfix="-summary-preproc.csv", 
                 try_loading=True,
                 ):
        """Initialize preprocessing summary storage.

        Parameters
        ----------
        output_folder : str | pathlib.Path
            Directory where the summary CSV is stored.
        file_name : str | pathlib.Path
            Source filename used to derive the summary filename.
        file_id : str | None, default=None
            Custom file identifier. If None, derived from ``file_name``.
        outputfile_subfix : str, default='-summary-preproc.csv'
            Filename suffix for the summary CSV.
        try_loading : bool, default=True
            If True, load an existing summary file if available.

        Returns
        -------
        None
        """
        print("Initializing SummaryPreprocessing object")
        file_name = Path(file_name).stem
        outputfile = file_name + outputfile_subfix
        super().__init__(output_folder=output_folder, 
                         output_file=outputfile, 
                         columns=[
                             "file_id", 
                             "step", 
                             "length", 
                             "%_corrected_data", 
                             "%_bad_data", 
                             "%_bad_channels",
                             "%_bad_times",
                             "n_splice_steps",
                             "n_splice_no_step",
                             "n_splice_undecidable", "n_splice_long",
                             ],
                         try_loading=try_loading)
        if file_id is None:
            file_id = file_name
        self.file_id = file_id

    def add_to_summary(self, step, raw, overwrite=False, artifacts=None):
        """Append one preprocessing summary row.

        Parameters
        ----------
        step : str
            Processing step label.
        raw : mne.io.BaseRaw
            Raw object whose artifact metrics will be summarized.
        overwrite : bool, default=False
            If True, replace an existing row for the same file and step.
        artifacts : ArtifactsRaw | None, default=None
            Artifacts of ``raw``; None: ``raw.artifacts`` if attached, or NaN
            metrics when there are none.

        Returns
        -------
        None
        """
        
        if not isinstance(raw, mne.io.BaseRaw):
            raise TypeError("raw must be an instance of mne.io.Raw")
        
        if any(((self.summary_df['file_id'] == self.file_id) & (self.summary_df['step'] == step))) and not overwrite:
            print(f"File {self.file_id} and step {step} already exist in the summary. Use overwrite=True to overwrite the existing entry.")
            return
        
        if any(((self.summary_df['file_id'] == self.file_id) & (self.summary_df['step'] == step))) and overwrite:
            self.remove_file_step_from_summary(self.file_id, step)
        
        length = raw.times.max()
        art = artifacts if artifacts is not None else getattr(raw, 'artifacts', None)
        if art is not None:
            corrected_data = np.round(np.sum(art.CCT) / np.size(art.CCT) * 100, 2)
            bad_data = np.round(np.sum(art.BCT) / np.size(art.BCT) * 100, 2)
            bad_channels = np.round(np.sum(art.BC) / np.size(art.BC) * 100, 2)
            bad_times = np.round(np.sum(art.BT) / np.size(art.BT) * 100, 2)
        else:
            corrected_data = np.nan
            bad_data = np.nan
            bad_channels = np.nan
            bad_times = np.nan

        # 'adaptive' splicing decisions so far (cumulative, counted per
        # channel and corrected/bad run); NaN if that method was not used
        splice = getattr(art, 'splice_stats', None) or {}
        row = {
            "file_id": self.file_id, "step": step, "length": length,
            "%_corrected_data": corrected_data, "%_bad_data": bad_data,
            "%_bad_channels": bad_channels, "%_bad_times": bad_times,
            "n_splice_steps": splice.get('step', np.nan),
            "n_splice_no_step": splice.get('no_step', np.nan),
            "n_splice_undecidable": splice.get('undecidable', np.nan),
            "n_splice_long": splice.get('long', np.nan),
        }
        # summaries loaded from older files may lack the newer columns
        for col in row:
            if col not in self.summary_df.columns:
                self.summary_df[col] = np.nan
        self.summary_df.loc[len(self.summary_df)] = [row.get(c, np.nan) for c in self.summary_df.columns]

class SummaryEpochs(Summary):
    """Summary table specialized for segmented/epoched outputs.

    Columns: ``n_events`` (events epoched, the length of ``drop_log``),
    ``n_dropped_mne`` (epochs MNE dropped, e.g. outside the data),
    ``n_removed_bad`` (bad epochs already removed), ``n_epochs`` (epochs in the
    object), ``n_bad_epochs`` / ``n_good_epochs`` (among them), the epoch length
    and the percentages of corrected / bad data, bad channels, bad times and bad
    epochs.
    """

    def __init__(self, 
                 output_folder, 
                 file_name,
                 file_id=None,
                 outputfile_subfix="-summary-epo.csv", 
                 try_loading=True,
                 ):
        """Initialize epochs summary storage.

        Parameters
        ----------
        output_folder : str | pathlib.Path
            Directory where the summary CSV is stored.
        file_name : str | pathlib.Path
            Source filename used to derive the summary filename.
        file_id : str | None, default=None
            Custom file identifier. If None, derived from ``file_name``.
        outputfile_subfix : str, default='-summary-epo.csv'
            Filename suffix for the summary CSV.
        try_loading : bool, default=True
            If True, load an existing summary file if available.
        """
        print("Initializing SummaryEpochs object")
        file_name = Path(file_name).stem
        outputfile = file_name + outputfile_subfix
        super().__init__(output_folder=output_folder, 
                         output_file=outputfile, 
                         columns=[
                             "file_id",
                             "step",
                             "n_events",
                             "n_dropped_mne",
                             "n_removed_bad",
                             "n_epochs",
                             "n_bad_epochs",
                             "n_good_epochs",
                             "length", 
                             "%_corrected_data", 
                             "%_bad_data", 
                             "%_bad_channels", 
                             "%_bad_times",
                             "%_bad_epochs",
                             ],
                         try_loading=try_loading)
        if file_id is None:
            file_id = file_name
        self.file_id = file_id

    def add_to_summary(self, step, epochs, overwrite=False, artifacts=None):
        """Append one epochs summary row.

        Parameters
        ----------
        step : str
            Processing step label.
        epochs : mne.BaseEpochs
            Epochs object whose artifact metrics will be summarized.
        overwrite : bool, default=False
            If True, replace an existing row for the same file and step.
        artifacts : ArtifactsEpochs | None, default=None
            Artifacts of ``epochs``; None: ``epochs.artifacts`` if attached.
        """
        if not isinstance(epochs, BaseEpochs):
            raise TypeError("epochs must be an instance of mne.BaseEpochs")
        exists = any((self.summary_df['file_id'] == self.file_id) & (self.summary_df['step'] == step))
        if exists and not overwrite:
            print(f"File {self.file_id} and step {step} already exist in the summary. Use overwrite=True to overwrite the existing entry.")
            return
        if exists:
            self.remove_file_step_from_summary(self.file_id, step)

        drop_log = list(epochs.drop_log)
        removed_bad = sum(1 for r in drop_log if "bad epoch" in r)
        dropped_mne = sum(1 for r in drop_log if len(r) and "bad epoch" not in r)
        art = artifacts if artifacts is not None else getattr(epochs, 'artifacts', None)
        row = dict(file_id=self.file_id, step=step, n_events=len(drop_log), n_dropped_mne=dropped_mne,
                   n_removed_bad=removed_bad, n_epochs=len(epochs),
                   length=float(epochs.times.max() - epochs.times.min()))
        if art is not None:
            be = art.bad_epochs() if hasattr(art, 'bad_epochs') else np.asarray(art.BE, bool)
            row.update({"n_bad_epochs": int(np.sum(be)), "n_good_epochs": int(len(be) - np.sum(be)),
                        "%_corrected_data": np.round(np.mean(art.CCT) * 100, 2),
                        "%_bad_data": np.round(np.mean(art.BCT) * 100, 2),
                        "%_bad_channels": np.round(np.mean(art.BC) * 100, 2),
                        "%_bad_times": np.round(np.mean(art.BT) * 100, 2),
                        "%_bad_epochs": np.round(np.mean(be) * 100, 2) if len(be) else np.nan})
        for col in row:
            if col not in self.summary_df.columns:
                self.summary_df[col] = np.nan
        self.summary_df.loc[len(self.summary_df)] = [row.get(c, np.nan) for c in self.summary_df.columns]


class StdOutLogger():
    """Redirect standard output to a log file during pipeline execution.

    Parameters
    ----------
    output_folder : str | pathlib.Path
        Directory that will store the log file.
    file_name : str | pathlib.Path
        Base filename used to derive the log filename.
    """

    def __init__(self, output_folder, file_name):
        """Initialize logger paths.

        Parameters
        ----------
        output_folder : str | pathlib.Path
            Destination folder for log output.
        file_name : str | pathlib.Path
            Base name used to create the log filename.

        Returns
        -------
        None
        """
        file_name = Path(file_name).stem
        self.output_folder = Path(output_folder)
        self.output_file = f"{file_name}_log.txt"
        self.output_full_path = self.output_folder / self.output_file

    def restore_stdout(self):
        """Reset the log file contents before a new run.

        Returns
        -------
        None
        """
        self.output_folder.mkdir(parents=True, exist_ok=True)
        self.output_full_path.write_text("")

    def redirect_stdout_to_file(self, restore=False):
        """Redirect ``sys.stdout`` to the configured log file.

        Parameters
        ----------
        restore : bool, default=False
            If True, clear the existing log file before redirecting.

        Returns
        -------
        None
        """
        self.output_folder.mkdir(parents=True, exist_ok=True)
        if restore:
            self.restore_stdout()
        self._original_stdout = sys.stdout
        sys.stdout = open(self.output_full_path, "w")

    def close(self):
        """Close the redirected standard-output stream and restore the original stdout.

        Returns
        -------
        None
        """
        sys.stdout.close()
        sys.stdout = self._original_stdout
