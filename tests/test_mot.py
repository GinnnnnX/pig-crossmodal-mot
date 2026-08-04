from pathlib import Path

import pytest

from pigmot.mot import MotRecord, MotWriter


def test_mot_record_uses_standard_ten_column_layout() -> None:
    record = MotRecord(1, 7, 2.5, 3.5, 4.5, 5.5, 0.75)
    assert record.to_line() == "1,7,2.500,3.500,4.500,5.500,0.750000,-1,-1,-1\\n"


def test_writer_protects_existing_prediction(tmp_path: Path) -> None:
    destination = tmp_path / "seq.txt"
    destination.write_text("existing\\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        with MotWriter(destination):
            pass


def test_writer_commits_on_success(tmp_path: Path) -> None:
    destination = tmp_path / "seq.txt"
    with MotWriter(destination) as writer:
        writer.write(MotRecord(1, 1, 1, 2, 3, 4, 0.5))
    assert destination.read_text(encoding="utf-8").startswith("1,1,1.000")
