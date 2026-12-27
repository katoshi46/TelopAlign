"""Windows portable PyInstaller onedir build script for TelopAlign."""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

APP_DEFAULT_NAME = "TelopAlign"

EXCLUDED_QT_MODULES: tuple[str, ...] = (
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebChannel",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DExtras",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtQuick3D",
    "PySide6.QtQml",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtCharts",
    "PySide6.QtGraphs",
    "PySide6.QtSql",
    "PySide6.QtDesigner",
    "PySide6.QtHelp",
    "PySide6.QtTest",
    "PySide6.QtUiTools",
    "PySide6.QtBluetooth",
    "PySide6.QtNfc",
    "PySide6.QtPositioning",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtWebSockets",
    "PySide6.QtXml",
    "PySide6.QtSvg",
    "PySide6.QtSvgWidgets",
    "tkinter",
    "matplotlib",
    "pytest",
    "IPython",
)

UNUSED_QT_DLL_PREFIXES: tuple[str, ...] = (
    "Qt6Quick",
    "Qt6Qml",
    "Qt6Pdf",
    "Qt6WebEngine",
    "Qt6WebChannel",
    "Qt6WebSockets",
    "Qt6Multimedia",
    "Qt6Designer",
    "Qt6Charts",
    "Qt6Graphs",
    "Qt6Sql",
    "Qt63D",
    "Qt6Bluetooth",
    "Qt6Nfc",
    "Qt6Positioning",
    "Qt6Sensors",
    "Qt6SerialPort",
    "Qt6Help",
    "Qt6Test",
)

README_TEXT_TEMPLATE = """{app_name}（便携版使用说明）
==========================================

1. 启动方式
   解压整个文件夹后，直接双击「{app_name}.exe」即可运行，无需安装 Python 或额外依赖。
   内置 bin/libmpv-2.dll（默认启用 D3D11VA 硬解，兼容 Intel 核显 / AMD / NVIDIA，失败自动回退软解）。
   暂停精调态自动启用双后端（PyAV 独立解码线程 + YUV420P 内存缓存 + GPU GLSL 直绘），前后翻帧如 Aegisub 般流畅。

2. 两条常用工作流
   - 从零做屏字：拖入视频 → 扫片找屏字 → 暂停拖框即后台对帧 → 按 G / Enter 提交并新建下一行 → 批量翻译 → 导出 ASS
   - 外部/LLM 粗轴精修：拖入视频与 .ass 粗轴（或粘贴 Dialogue:）→ 点击行自动跳转粗轴中点 → 若无框直接拖框原地补齐并精对帧 → 复核微调 → 导出 ASS

3. 常用快捷键与交互
   - 播放 / 暂停：Space
   - 按住临时倍速扫片：E（默认 3.0x，松手恢复）
   - 逐帧步进：Left / Right（鼠标位于视频区时可用滚轮上下逐帧）
   - 倍率快跳：Alt+Left / Alt+Right（或 Alt+1 / Alt+2，以及全局 Alt+滚轮）
   - 提交本条并新建下一行：G / Enter / 鼠标中键
   - 校对跳首帧 / 尾帧：Ctrl+1 / Ctrl+4
   - 撤销 / 重做：Ctrl+Z / Ctrl+Y（或 Ctrl+Shift+Z）
   - 保存工程：Ctrl+S（另存为 Ctrl+Shift+S）
   - 拖入支持：支持直接将视频、.ass 字幕、工程文件（.sta.json）拖入主窗口或下方字幕栏

4. 翻译、取色与导出
   - 导出拼图：支持「复制拼图到剪贴板」+ 可自定义编辑并一键复制的 Prompt，也支持保存 PNG 文件
   - API 批量翻译：可选在「设置 -> API 翻译与 Prompt」配置 OpenAI 兼容多模态 VLM（BYOK）
   - 自动取色：仅自动识别并管理 \\1c（字色）与 \\3c（描边色），绝不改动或覆盖手写 \\bord / \\shad
   - 默认样式：横排默认「屏字」，竖排自动识别并切换为「屏字 - 竖」
   - 批量开关受控 Tag：选中多行（或点「全选」）后，可直接在编辑区复选框或右键菜单批量开关 \\pos / \\fad / 颜色

5. 配置文件与目录
   - config.json：个人键位预设、倍速、步进、双后端缓存上限、API 密钥与固定 Prompt 预设（分享前请移除个人 API Key）
   - autosave/：类 Aegisub 定时自动保存的 .sta.json 与 .ass 备份
   - hard_samples/：保存的难例真值样本（用于评测与后续模型微调）
"""


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _locate_libmpv(root: Path) -> Path | None:
    for candidate in (
        root / "bin" / "libmpv-2.dll",
        root / "libmpv-2.dll",
        root / "bin" / "mpv-2.dll",
    ):
        if candidate.is_file():
            return candidate
    return None


def _dir_size_bytes(path: Path) -> int:
    total = 0
    for f in path.rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return total


def _slim_bundle(app_dir: Path) -> tuple[int, list[str]]:
    """Remove duplicate OpenCV FFmpeg binaries and unused Qt6 libraries/translations."""
    removed_bytes = 0
    removed_notes: list[str] = []
    internal = app_dir / "_internal"
    if not internal.is_dir():
        return 0, removed_notes

    # 1. Duplicate FFmpeg DLL bundled inside opencv-python (~45 MB; we use PyAV + libmpv)
    cv2_dir = internal / "cv2"
    if cv2_dir.is_dir():
        for dll in cv2_dir.glob("opencv_videoio_ffmpeg*.dll"):
            try:
                sz = dll.stat().st_size
                dll.unlink()
                removed_bytes += sz
                removed_notes.append(f"cv2/{dll.name} ({sz / 1048576:.1f} MB)")
            except OSError:
                pass

    # 2. Unused Qt6 translations and leftover excluded Qt6 DLLs
    pyside_dir = internal / "PySide6"
    if pyside_dir.is_dir():
        trans_dir = pyside_dir / "translations"
        if trans_dir.is_dir():
            sz = _dir_size_bytes(trans_dir)
            shutil.rmtree(trans_dir, ignore_errors=True)
            removed_bytes += sz
            removed_notes.append(f"PySide6/translations ({sz / 1048576:.1f} MB)")

        for f in list(pyside_dir.glob("*.dll")):
            if f.name.startswith(UNUSED_QT_DLL_PREFIXES):
                try:
                    sz = f.stat().st_size
                    f.unlink()
                    removed_bytes += sz
                    removed_notes.append(f"PySide6/{f.name} ({sz / 1048576:.1f} MB)")
                except OSError:
                    pass

    return removed_bytes, removed_notes


def build_pyinstaller_command(
    root: Path,
    *,
    name: str,
    dist_dir: Path,
    work_dir: Path,
    libmpv_dll: Path | None,
    icon_path: Path | None = None,
    icon_png_path: Path | None = None,
) -> list[str]:
    sep = ";" if sys.platform == "win32" else ":"
    entry = root / "src" / "main.py"
    icon_ico = icon_path if icon_path is not None else (root / "assets" / "app_icon.ico")
    icon_png = icon_png_path if icon_png_path is not None else (root / "assets" / "app_icon.png")

    # Stage custom icons under canonical names app_icon.ico / app_icon.png when overridden.
    staged_ico = icon_ico
    staged_png = icon_png
    if (icon_ico.is_file() and icon_ico.name != "app_icon.ico") or (
        icon_png.is_file() and icon_png.name != "app_icon.png"
    ):
        stage_dir = work_dir / "brand_assets"
        stage_dir.mkdir(parents=True, exist_ok=True)
        if icon_ico.is_file():
            staged_ico = stage_dir / "app_icon.ico"
            shutil.copy2(icon_ico, staged_ico)
        if icon_png.is_file():
            staged_png = stage_dir / "app_icon.png"
            shutil.copy2(icon_png, staged_png)

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--onedir",
        "--windowed",
        "--noconfirm",
        "--clean",
        "--name",
        name,
        "--paths",
        str(root / "src"),
        "--distpath",
        str(dist_dir),
        "--workpath",
        str(work_dir),
        "--specpath",
        str(work_dir),
    ]

    if staged_ico.is_file():
        cmd.extend(["--icon", str(staged_ico)])
        cmd.extend(["--add-data", f"{staged_ico}{sep}assets"])
    if staged_png.is_file():
        cmd.extend(["--add-data", f"{staged_png}{sep}assets"])

    for mod in EXCLUDED_QT_MODULES:
        cmd.extend(["--exclude-module", mod])

    # Avoid bundling libmpv twice: we copy a single copy to <app_dir>/bin/libmpv-2.dll after build.
    _ = libmpv_dll
    cmd.append(str(entry))
    return cmd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build portable Windows onedir package.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print plan without running PyInstaller.",
    )
    parser.add_argument("--name", default=APP_DEFAULT_NAME, help="Output app/folder name.")
    parser.add_argument("--icon", default="", help="Optional custom .ico path (defaults to assets/app_icon.ico).")
    parser.add_argument("--icon-png", default="", help="Optional custom .png icon path (defaults to assets/app_icon.png).")
    parser.add_argument("--dist-dir", default="dist", help="Output dist directory.")
    parser.add_argument("--work-dir", default="build", help="PyInstaller work/spec directory.")
    args = parser.parse_args(argv)

    root = _project_root()
    entry = root / "src" / "main.py"
    icon_ico = (
        (Path(args.icon) if Path(args.icon).is_absolute() else root / args.icon)
        if args.icon
        else (root / "assets" / "app_icon.ico")
    )
    icon_png = (
        (Path(args.icon_png) if Path(args.icon_png).is_absolute() else root / args.icon_png)
        if args.icon_png
        else (root / "assets" / "app_icon.png")
    )
    dist_dir = Path(args.dist_dir) if Path(args.dist_dir).is_absolute() else root / args.dist_dir
    work_dir = Path(args.work_dir) if Path(args.work_dir).is_absolute() else root / args.work_dir
    app_dir = dist_dir / args.name
    libmpv_dll = _locate_libmpv(root)
    has_pyinstaller = importlib.util.find_spec("PyInstaller") is not None

    errors: list[str] = []
    if not entry.is_file():
        errors.append(f"缺少入口文件: {entry}")
    if libmpv_dll is None:
        errors.append("未找到 libmpv-2.dll（请先运行 scripts/setup_libmpv.py 放置到 bin/libmpv-2.dll）")

    cmd = build_pyinstaller_command(
        root,
        name=args.name,
        dist_dir=dist_dir,
        work_dir=work_dir,
        libmpv_dll=libmpv_dll,
        icon_path=icon_ico,
        icon_png_path=icon_png,
    )

    print("=== Portable Build Plan ===")
    print(f"Project root : {root}")
    print(f"Entry point  : {entry} ({'OK' if entry.is_file() else 'MISSING'})")
    print(f"libmpv DLL   : {libmpv_dll if libmpv_dll else 'MISSING'}")
    print(f"App icon     : {icon_ico} ({'OK' if icon_ico.is_file() else 'MISSING'})")
    print(f"PyInstaller  : {'OK' if has_pyinstaller else 'NOT INSTALLED'}")
    print(f"Output dir   : {app_dir}")
    print(f"Excludes     : {', '.join(EXCLUDED_QT_MODULES)}")
    print("Bundle manifest:")
    print(f"  - {args.name}.exe")
    print("  - bin/libmpv-2.dll (single copy)")
    print("  - assets/app_icon.png & app_icon.ico")
    print("  - README_使用说明.txt")
    print("  - config.json (runtime user config)")
    print("  - autosave/ (runtime auto-save directory)")
    print("Command:")
    print("  " + " ".join(f'"{part}"' if " " in part else part for part in cmd))

    if args.dry_run:
        if errors:
            for err in errors:
                print(f"[WARN] {err}", file=sys.stderr)
        print("Dry-run completed.")
        return 0

    if not has_pyinstaller:
        errors.append("未安装 PyInstaller，请先执行: pip install pyinstaller")

    if errors:
        for err in errors:
            print(f"[ERROR] {err}", file=sys.stderr)
        return 1

    print("Running PyInstaller...")
    proc = subprocess.run(cmd, cwd=str(root), check=False)
    if proc.returncode != 0:
        return proc.returncode

    app_dir.mkdir(parents=True, exist_ok=True)
    if args.name != APP_DEFAULT_NAME:
        brand_dir = app_dir / "assets"
        brand_dir.mkdir(parents=True, exist_ok=True)
        (brand_dir / "brand.json").write_text(
            json.dumps({"app_name": args.name}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    if libmpv_dll is not None:
        bin_dir = app_dir / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(libmpv_dll, bin_dir / libmpv_dll.name)

    removed_bytes, removed_notes = _slim_bundle(app_dir)
    if removed_notes:
        print(f"Slimmed {removed_bytes / 1048576:.1f} MB:")
        for note in removed_notes:
            print(f"  - removed {note}")

    readme_path = app_dir / "README_使用说明.txt"
    readme_path.write_text(README_TEXT_TEMPLATE.format(app_name=args.name), encoding="utf-8")
    (app_dir / "autosave").mkdir(parents=True, exist_ok=True)

    total_mb = _dir_size_bytes(app_dir) / 1048576.0
    print(f"Portable build ready: {app_dir} ({total_mb:.1f} MB uncompressed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
