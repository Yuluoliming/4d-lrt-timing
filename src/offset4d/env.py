"""Storage hygiene for OFFSET-4D: every cache on E:\\Q4D-LRT, plus a free-space audit.

Import this module first (``import offset4d.env``) in any script that may download, compile or cache.
It sets the cache variables before numba / matplotlib / huggingface read them and refuses to run
if the project root is on C:.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import platform
import shutil
import sys
from pathlib import Path

ROOT = Path(os.environ.get("Q4D_ROOT", r"E:\Q4D-LRT"))
CACHE = ROOT / ".cache"

_VARS = {
    "PIP_CACHE_DIR": CACHE / "pip",
    "HF_HOME": CACHE / "hf",
    "HF_DATASETS_CACHE": CACHE / "hf" / "datasets",
    "HUGGINGFACE_HUB_CACHE": CACHE / "hf" / "hub",
    "XDG_CACHE_HOME": CACHE / "xdg",
    "NUMBA_CACHE_DIR": CACHE / "numba",
    "MPLCONFIGDIR": CACHE / "mpl",
    "PYTHONPYCACHEPREFIX": CACHE / "pycache",
    "TMP": CACHE / "tmp",
    "TEMP": CACHE / "tmp",
    "TMPDIR": CACHE / "tmp",
    "COLLIDERML_CACHE": CACHE / "colliderml",
}


def lock_caches() -> dict[str, str]:
    """Point all cache variables at E:\\Q4D-LRT\\.cache (created if missing). Returns the mapping."""
    if sys.platform == "win32" and str(ROOT.drive).upper() == "C:":
        raise RuntimeError("OFFSET-4D red line: the project root must not be on C:")
    out = {}
    for k, p in _VARS.items():
        p.mkdir(parents=True, exist_ok=True)
        os.environ[k] = str(p)
        out[k] = str(p)
    import tempfile

    tempfile.tempdir = str(CACHE / "tmp")
    return out


def disk_snapshot() -> dict:
    """Free / used space of C: and E: (Windows) or of / and the project root (elsewhere)."""
    drives = ["C:\\", "E:\\"] if sys.platform == "win32" else ["/", str(ROOT)]
    snap = {"time": _dt.datetime.now().isoformat(timespec="seconds"), "host": platform.node(), "drives": {}}
    for d in drives:
        try:
            u = shutil.disk_usage(d)
            snap["drives"][d] = {"total_gb": round(u.total / 1e9, 1), "used_gb": round(u.used / 1e9, 1),
                                 "free_gb": round(u.free / 1e9, 1)}
        except OSError as e:  # drive missing
            snap["drives"][d] = {"error": str(e)}
    return snap


def assert_c_headroom(min_free_gb: float = 40.0) -> None:
    """Abort a job if C: has dropped below the headroom (a sign that something is caching on C:)."""
    if sys.platform != "win32":
        return
    free = shutil.disk_usage("C:\\").free / 1e9
    if free < min_free_gb:
        raise RuntimeError(f"C: free space {free:.1f} GB < {min_free_gb} GB: stop and find what is writing to C:")


lock_caches()

if __name__ == "__main__":
    print(json.dumps({"caches": {k: str(v) for k, v in _VARS.items()}, "disk": disk_snapshot()}, indent=1))
