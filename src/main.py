"""Application entry point for TelopAlign."""

from __future__ import annotations

import ctypes
import json
import sys

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from core.config import load_config
from core.mpv_loader import ensure_libmpv_path, get_app_dir, get_app_name, get_resource_path
from ui.main_window import MainWindow

APP_NAME = "TelopAlign"
APP_USER_MODEL_ID = "TelopAlign.Desktop.1"


def _load_app_icon() -> QIcon:
    for rel in ("assets/app_icon.png", "assets/app_icon.ico"):
        path = get_resource_path(rel)
        if path.is_file():
            icon = QIcon(str(path))
            if not icon.isNull():
                return icon
    return QIcon()


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    smoke_test = "--smoke-test" in args

    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
        except Exception:
            pass

    dll_path = ensure_libmpv_path()
    app_dir = get_app_dir()
    config_path = app_dir / "config.json"
    config = load_config(config_path)

    app_name = get_app_name(APP_NAME)
    app = QApplication(sys.argv)
    app.setApplicationName(app_name)
    app.setApplicationDisplayName(app_name)

    icon = _load_app_icon()
    if not icon.isNull():
        app.setWindowIcon(icon)

    window = MainWindow(config=config, config_path=config_path)
    if not icon.isNull():
        window.setWindowIcon(icon)

    if smoke_test:
        import av
        import cv2
        import mpv  # noqa: F401
        import numpy

        report = {
            "ok": True,
            "app_name": app_name,
            "frozen": bool(getattr(sys, "frozen", False)),
            "app_dir": str(app_dir),
            "libmpv": str(dll_path) if dll_path else None,
            "icon_loaded": not icon.isNull(),
            "av": getattr(av, "__version__", ""),
            "cv2": getattr(cv2, "__version__", ""),
            "numpy": getattr(numpy, "__version__", ""),
            "title": window.windowTitle(),
        }
        print(json.dumps(report, ensure_ascii=False), flush=True)
        window.close()
        return 0

    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
