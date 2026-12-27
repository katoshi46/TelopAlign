"""Locate and register libmpv-2.dll on Windows before importing python-mpv."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

_DLL_NAMES = ("libmpv-2.dll", "mpv-2.dll")
_REGISTERED_DIRS: list[Any] = []


def get_app_dir() -> Path:
    """Return executable directory when frozen, or project root during development."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def get_resource_path(relative: str | Path) -> Path:
    """Locate a bundled read-only asset across dev and PyInstaller frozen layouts."""
    rel = Path(relative)
    candidates: list[Path] = [get_app_dir() / rel]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / rel)
    candidates.append(Path(__file__).resolve().parents[2] / rel)
    for cand in candidates:
        if cand.exists():
            return cand
    return get_app_dir() / rel


def get_app_name(default: str = "TelopAlign") -> str:
    """Return optional display name from ``assets/brand.json``, falling back to ``default``."""
    brand_path = get_resource_path("assets/brand.json")
    if brand_path.is_file():
        try:
            data = json.loads(brand_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                name = str(data.get("app_name", "")).strip()
                if name:
                    return name
        except Exception:
            pass
    return default


def _default_project_root() -> Path:
    return get_app_dir()


def ensure_libmpv_path(project_root: Path | None = None) -> Path | None:
    """Search ``<root>/bin/``, ``<root>/``, ``_MEIPASS``, and ``PATH`` for ``libmpv-2.dll``.

    On Windows, registers the containing directory via ``os.add_dll_directory``
    and prepends it to ``os.environ["PATH"]`` so ``import mpv`` succeeds.
    Returns the discovered DLL path, or ``None`` if not found.
    """
    search_dirs: list[Path] = []
    if project_root is not None:
        search_dirs.extend([project_root / "bin", project_root])
    else:
        app_dir = get_app_dir()
        search_dirs.extend([app_dir / "bin", app_dir])
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            mp = Path(meipass)
            search_dirs.extend([mp / "bin", mp])

    found: Path | None = None
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for name in _DLL_NAMES:
            candidate = directory / name
            if candidate.is_file():
                found = candidate.resolve()
                break
        if found is not None:
            break

    if found is None:
        for name in _DLL_NAMES:
            which_path = shutil.which(name)
            if which_path:
                found = Path(which_path).resolve()
                break

    if found is None:
        return None

    dll_dir = str(found.parent)
    current_path = os.environ.get("PATH", "")
    path_parts = current_path.split(os.pathsep) if current_path else []
    if dll_dir not in path_parts:
        os.environ["PATH"] = f"{dll_dir}{os.pathsep}{current_path}" if current_path else dll_dir

    if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
        try:
            handle = os.add_dll_directory(dll_dir)
            _REGISTERED_DIRS.append(handle)
        except OSError:
            pass

    return found
