"""What a run was made from, so that a number in a results file can be traced back and re-run.

    >>> info = run_provenance(["data/gt/vocab_annotations.jsonl"])
    >>> sorted(info)
    ['data', 'git', 'packages', 'python']

`git` holds the commit and whether the working tree had uncommitted changes (a dirty tree means the commit
alone does not reproduce the run). `data` holds the SHA-256 and size of every input file named, so a later
change to the ground truth shows up as a different hash.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import platform
import subprocess
from collections.abc import Iterable
from importlib import metadata
from pathlib import PurePath
from typing import Any

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PACKAGES = ("torch", "numpy", "scipy", "scikit-image", "pillow", "opencv-python-headless", "uharfbuzz", "fonttools")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_state(root: str = _ROOT) -> dict:
    """Commit, branch and dirty flag of the repository; {} where git or the repository is missing."""

    def run(*args: str) -> str:
        return subprocess.run(["git", "-C", root, *args], capture_output=True, text=True, check=True).stdout.strip()

    try:
        return {
            "commit": run("rev-parse", "HEAD"),
            "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(run("status", "--porcelain", "--untracked-files=no")),
        }
    except (OSError, subprocess.CalledProcessError):
        return {}


def package_versions(names: Iterable[str] = _PACKAGES) -> dict[str, str]:
    out: dict[str, str] = {}
    for n in names:
        with contextlib.suppress(metadata.PackageNotFoundError):
            out[n] = metadata.version(n)
    return out


def data_key(path: str | PurePath) -> str:
    """One spelling of a path on every system: Windows separators become `/`, so records from both compare."""
    return PurePath(path).as_posix()


def run_provenance(data_files: Iterable[str | None] = ()) -> dict[str, Any]:
    data: dict[str, dict[str, Any]] = {}
    for p in data_files:
        if p and os.path.isfile(p):
            data[data_key(p)] = {"sha256": sha256_file(p), "bytes": os.path.getsize(p)}
    return {"git": git_state(), "python": platform.python_version(), "packages": package_versions(), "data": data}
