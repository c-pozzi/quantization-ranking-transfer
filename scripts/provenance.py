"""
Provenance block stored in every result JSON: which code, packages and
machine produced it.

The VM copy has no .git (sync_vm.sh excludes it), so `sync_vm.sh push`
writes CODE_VERSION at the project root; git is used when available.
"""
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("torch", "transformers", "compressed-tensors", "aihwkit", "vllm",
            "llmcompressor", "lm_eval", "datasets")


def _code_version():
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "scripts"],
                                    capture_output=True, text=True).stdout.strip())
        return {"commit": commit, "dirty": dirty, "source": "git"}
    except (OSError, subprocess.CalledProcessError):
        pass
    f = ROOT / "CODE_VERSION"
    if f.exists():
        commit, _, flag = f.read_text().strip().partition(" ")
        return {"commit": commit, "dirty": flag == "dirty", "source": "CODE_VERSION"}
    return {"commit": None, "dirty": None, "source": None}


def _gpu():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True).stdout.strip()
        return out.splitlines()[0] if out else None
    except (OSError, subprocess.CalledProcessError):
        return None


def provenance():
    versions = {}
    for pkg in PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    return {
        "code": _code_version(),
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "gpu": _gpu(),
        "python": platform.python_version(),
        "packages": versions,
        "argv": sys.argv,
    }
