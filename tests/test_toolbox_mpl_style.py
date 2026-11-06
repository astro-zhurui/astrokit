from pathlib import Path

import matplotlib as mpl
import pytest
from matplotlib import font_manager

from astrokit.toolbox.utils import set_mpl_style


def _faces_from(font_dir):
    font_dir = font_dir.resolve()
    return [
        font for font in font_manager.fontManager.ttflist
        if Path(font.fname).resolve().is_relative_to(font_dir)
    ]


def test_set_mpl_style_registers_times_new_roman_once(tmp_path, monkeypatch):
    source = Path.home() / ".local" / "share" / "fonts" / "TimesNewRoman"
    font_files = sorted(source.glob("*.ttf")) if source.is_dir() else []
    if not font_files:
        pytest.skip("Times New Roman fonts are not installed")

    font_dir = tmp_path / ".local" / "share" / "fonts" / "TimesNewRoman"
    font_dir.mkdir(parents=True)
    for path in font_files:
        (font_dir / path.name).write_bytes(path.read_bytes())
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    original = mpl.rcParams.copy()
    try:
        assert _faces_from(font_dir) == []
        set_mpl_style()
        registered = {Path(font.fname).resolve() for font in _faces_from(font_dir)}
        assert registered == {path.resolve() for path in font_dir.glob("*.ttf")}
        font_manager.findfont("Times New Roman", fallback_to_default=False)
        set_mpl_style()
        assert {Path(font.fname).resolve() for font in _faces_from(font_dir)} == registered
    finally:
        mpl.rcParams.update(original)


def test_set_mpl_style_ignores_a_missing_font_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    original = mpl.rcParams.copy()
    try:
        set_mpl_style()
    finally:
        mpl.rcParams.update(original)
