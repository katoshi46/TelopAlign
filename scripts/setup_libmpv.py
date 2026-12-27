"""Download and extract generic x86_64 libmpv-2.dll into bin/ for Windows."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from core.mpv_loader import ensure_libmpv_path  # noqa: E402

RELEASES_API = "https://api.github.com/repos/shinchiro/mpv-winbuild-cmake/releases/latest"
TARGET_DLL = PROJECT_ROOT / "bin" / "libmpv-2.dll"

MANUAL_HELP = (
    "Could not automatically download libmpv-2.dll.\n"
    "Manual setup:\n"
    "  1. Visit https://github.com/shinchiro/mpv-winbuild-cmake/releases/latest\n"
    "  2. Download the generic archive matching mpv-dev-x86_64-*.7z (prefer non-v3)\n"
    f"  3. Extract libmpv-2.dll into: {TARGET_DLL}\n"
)


def _select_asset(assets: list[dict]) -> dict | None:
    candidates = [
        a
        for a in assets
        if str(a.get("name", "")).startswith("mpv-dev-x86_64-")
        and str(a.get("name", "")).endswith(".7z")
    ]
    if not candidates:
        return None
    non_v3 = [a for a in candidates if "v3" not in str(a.get("name", "")).lower()]
    return (non_v3 or candidates)[0]


def main() -> int:
    existing = ensure_libmpv_path(PROJECT_ROOT)
    if existing is not None:
        print(f"libmpv already available: {existing}")
        return 0

    try:
        req = urllib.request.Request(
            RELEASES_API,
            headers={"User-Agent": "screen-text-aligner-setup/0.1"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            release = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        print(f"[WARN] Failed to query GitHub releases: {exc}\n{MANUAL_HELP}")
        return 0

    asset = _select_asset(release.get("assets", []))
    if asset is None:
        print(f"[WARN] No matching mpv-dev-x86_64-*.7z asset found.\n{MANUAL_HELP}")
        return 0

    url = asset["browser_download_url"]
    name = asset["name"]
    print(f"Downloading {name} ...")

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        archive_path = tmp_dir / name
        extract_dir = tmp_dir / "extracted"
        extract_dir.mkdir(parents=True, exist_ok=True)

        try:
            dl_req = urllib.request.Request(
                url,
                headers={"User-Agent": "screen-text-aligner-setup/0.1"},
            )
            with urllib.request.urlopen(dl_req, timeout=120) as resp, archive_path.open("wb") as fh:
                shutil.copyfileobj(resp, fh)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"[WARN] Failed to download {name}: {exc}\n{MANUAL_HELP}")
            return 0

        try:
            proc = subprocess.run(
                ["tar.exe", "-xf", str(archive_path), "-C", str(extract_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError as exc:
            print(f"[WARN] Failed to run tar.exe: {exc}\n{MANUAL_HELP}")
            return 0

        if proc.returncode != 0:
            print(
                f"[WARN] tar.exe extraction failed (exit {proc.returncode}): "
                f"{proc.stderr.strip()}\n{MANUAL_HELP}"
            )
            return 0

        matches = list(extract_dir.rglob("libmpv-2.dll"))
        if not matches:
            print(f"[WARN] libmpv-2.dll not found inside {name}.\n{MANUAL_HELP}")
            return 0

        TARGET_DLL.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(matches[0], TARGET_DLL)
        print(f"Installed libmpv-2.dll -> {TARGET_DLL}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
