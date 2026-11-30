"""File selection (apice.io.get_files_to_process)."""

from apice.io import get_files_to_process


def test_sidecars_are_not_inputs(tmp_path):
    for name in ("s1-preproc-raw.fif", "s1-preproc-raw-apice.npz", "s2-preproc-raw.fif", "s2-preproc-raw-apice.npz"):
        (tmp_path / name).write_bytes(b"")
    names = lambda files: [f.name for f in files]
    assert names(get_files_to_process(tmp_path)) == ["s1-preproc-raw.fif", "s2-preproc-raw.fif"]
    assert names(get_files_to_process(tmp_path, data_selection_method=["s1*"])) == ["s1-preproc-raw.fif"]
    out = tmp_path / "out"
    out.mkdir()
    (out / "s1-preproc-raw-epo.fif").write_bytes(b"")
    assert names(get_files_to_process(tmp_path, out, "new", "*-epo.fif")) == ["s2-preproc-raw.fif"]
