"""Provenance records must read the same whichever system made the run."""

from pathlib import PurePosixPath, PureWindowsPath

from chinukpipa.provenance import data_key, run_provenance, sha256_file


def test_data_key_uses_forward_slashes_on_every_system():
    assert data_key(PureWindowsPath(r"synth2\part0\labels.tsv")) == "synth2/part0/labels.tsv"
    assert data_key(PurePosixPath("synth2/part0/labels.tsv")) == "synth2/part0/labels.tsv"


def test_run_provenance_records_named_files_and_skips_missing_ones(tmp_path):
    f = tmp_path / "labels.tsv"
    f.write_text("a\tb\n", encoding="utf-8")
    data = run_provenance([str(f), str(tmp_path / "missing.tsv"), None])["data"]
    assert data == {f.as_posix(): {"sha256": sha256_file(str(f)), "bytes": 4}}
