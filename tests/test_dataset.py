from pathlib import Path

from pigmot.dataset import discover_sequences


def test_discovers_mot_children(tmp_path: Path) -> None:
    (tmp_path / "sequence_a" / "img1").mkdir(parents=True)
    (tmp_path / "sequence_b" / "img1").mkdir(parents=True)
    discovered = discover_sequences(tmp_path)
    assert [sequence.name for sequence in discovered] == ["sequence_a", "sequence_b"]
    assert all(sequence.kind == "mot" for sequence in discovered)
