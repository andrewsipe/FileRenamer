"""An interrupted rename can always be undone, and recovery never deletes a font. Also the deduper and organizer moves."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_conflict_e2e import ROOT, make_font  # noqa: E402

import fontrenamer.renamer as renamer  # noqa: E402
from fontrenamer.organizer import atomic_move_file  # noqa: E402

LOG = renamer.TRANSACTION_FILENAME


def _ps_names(folder: Path) -> dict:
    from fontTools.ttLib import TTFont
    return {p.name: TTFont(p)["name"].getDebugName(6) for p in sorted(folder.glob("*.ttf"))}


def _interrupt_reading(monkeypatch, *, restore: bool = True):
    """Ctrl-C on the second font read. Without restore, the process dies before it can put names back."""
    real, calls = renamer.extract_metadata, {"n": 0}

    def boom(path):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        return real(path)

    monkeypatch.setattr(renamer, "extract_metadata", boom)
    if not restore:
        monkeypatch.setattr(renamer, "cleanup_temp_files", lambda *a: 0)


def test_ctrl_c_while_reading_puts_every_name_back(tmp_path, monkeypatch):
    for i in range(3):
        make_font(tmp_path / f"file{i}.ttf", ps=f"Probe{i}-Regular")
    _interrupt_reading(monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        renamer.process_directory(tmp_path, show_progress=False)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["file0.ttf", "file1.ttf", "file2.ttf"]


def test_recover_restores_names_from_the_log_in_the_top_folder(tmp_path, monkeypatch):
    for i in range(3):
        make_font(tmp_path / f"file{i}.ttf", ps=f"Probe{i}-Regular")
    (tmp_path / "sub").mkdir()
    _interrupt_reading(monkeypatch, restore=False)
    with pytest.raises(KeyboardInterrupt):
        renamer.process_directory(tmp_path, show_progress=False)
    assert all(p.name.startswith("_tmp_") for p in tmp_path.glob("*.ttf")) and (tmp_path / LOG).exists()

    code = "import sys; sys.path.insert(0, %r); from fontrenamer.renamer import main; sys.argv=['fontrenamer','--recover','-r',%r]; main()"
    subprocess.run([sys.executable, "-c", code % (str(ROOT), str(tmp_path))], check=True, capture_output=True, timeout=60)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["file0.ttf", "file1.ttf", "file2.ttf", "sub"]


def test_recover_never_deletes_a_font_whose_old_name_is_taken(tmp_path):
    make_font(tmp_path / "Probe-Regular.ttf", ps="Probe-Regular")
    make_font(tmp_path / "_tmp_0123456789ab.ttf", ps="Gadget-Regular")
    (tmp_path / LOG).write_text('{"temp_mapping": {"_tmp_0123456789ab.ttf": "Probe-Regular.ttf"}}')
    assert renamer.recover_orphaned_temp_files(tmp_path) == 1
    assert _ps_names(tmp_path) == {"Probe-Regular.ttf": "Probe-Regular", "Probe-Regular~recovered.ttf": "Gadget-Regular"}
    assert not (tmp_path / LOG).exists()


def test_a_finished_run_leaves_no_log_or_cache(tmp_path):
    make_font(tmp_path / "a.ttf", ps="Probe-Regular")
    renamer.process_directory(tmp_path, show_progress=False)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["Probe-Regular.ttf"]


def test_the_deduper_looks_only_at_the_files_named(tmp_path):
    make_font(tmp_path / "a.ttf", ps="Probe-Regular")
    (tmp_path / "b.ttf").write_bytes((tmp_path / "a.ttf").read_bytes())
    make_font(tmp_path / "c.ttf", ps="Tinker-Regular")
    (tmp_path / "d.ttf").write_bytes((tmp_path / "c.ttf").read_bytes())
    code = "import sys; sys.path.insert(0, %r); from fontrenamer.deduper import main; sys.argv=['fontdeduper','-n',%r,%r]; sys.exit(main())"
    out = subprocess.run([sys.executable, "-c", code % (str(ROOT), str(tmp_path / "a.ttf"), str(tmp_path / "b.ttf"))],
                         capture_output=True, text=True, timeout=60).stdout
    assert "Would remove 1" in out, out[-500:]


def test_an_organizer_move_on_one_disk_is_a_rename(tmp_path):
    src = make_font(tmp_path / "x.ttf")
    inode = src.stat().st_ino
    (tmp_path / "sorted" / "P").mkdir(parents=True)
    atomic_move_file(src, tmp_path / "sorted" / "P" / "x.ttf")
    assert (tmp_path / "sorted" / "P" / "x.ttf").stat().st_ino == inode
