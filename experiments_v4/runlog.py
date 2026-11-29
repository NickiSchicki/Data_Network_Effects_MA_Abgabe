"""The record of what ran: results/RUNLOG.csv, one line per run that
computed at least one cell (both instantiations): when, how long, on which
machine, which notebook and models, how many cells, with which code and
which library versions.

start_run() is called before the first cell and notes the commit the run
starts with; log_run() is called after the last cell and appends the line.
"""
from __future__ import annotations

import platform as host_platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

V3_DIR = Path(__file__).resolve().parent
RUNLOG = V3_DIR / "results" / "RUNLOG.csv"


def code_version(code_paths: list[str]) -> tuple[str, bool]:
    """The git commit of experiments_v3 and whether the given code paths
    have uncommitted changes."""
    def git(*arguments):
        return subprocess.run(["git", *arguments], cwd=V3_DIR, capture_output=True, text=True).stdout.strip()
    commit = git("rev-parse", "--short", "HEAD") or "unknown"
    uncommitted = bool(git("status", "--porcelain", "--", *code_paths))
    return commit, uncommitted


def start_run(code_paths: list[str]) -> dict:
    """Record which code a run starts with."""
    commit, uncommitted = code_version(code_paths)
    info = {"started": time.time(),
            "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
            "commit": commit, "uncommitted": uncommitted, "code_paths": code_paths}
    print(f"run starts with commit {commit}" + (" (with uncommitted changes)" if uncommitted else ""))
    return info


def library_versions() -> dict:
    """Library versions, read from the package metadata rather than by import:
    xgboost and torch each bring their own OpenMP runtime, and a process that
    has loaded one must not load the other (amazon/models/neural.py,
    one_runtime_only; the first run log of 03_run_E4 once pulled xgboost into
    the bert4rec lane and the E4b cells after it refused to start). The GPU
    name is read from torch only where the process has already imported it."""
    import sys
    from importlib import metadata

    import numpy, scipy, sklearn
    versions = {"python": host_platform.python_version(), "numpy": numpy.__version__,
                "pandas": pd.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__}
    for name in ("xgboost", "torch"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    torch = sys.modules.get("torch")
    if torch is not None:
        versions["torch"] += f" cuda ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else " cpu"
    return versions


def log_run(notebook: str, experiment: str, computed: int, existed: int, start: dict, models: str,
            log_file: Path = RUNLOG) -> None:
    """Append one line to results/RUNLOG.csv (or log_file), if this run computed anything.
    A run that only found existing cells changes no result, so it is not
    logged (re-running a notebook to refresh its figures is not a new run)."""
    seconds = time.time() - start["started"]
    if computed == 0:
        print(f"nothing new computed ({existed} cells already there); no entry in the run log")
        return
    commit = start["commit"] + (" + changes" if start["uncommitted"] else "")
    row = pd.DataFrame([{
        "started_utc": start["started_utc"],
        "minutes": round(seconds / 60, 1),
        "machine": host_platform.node(),
        "notebook": notebook,
        "experiment": experiment,
        "models": models,
        "cells_computed": computed,
        "commit": commit,
        **library_versions(),
    }])
    log_file.parent.mkdir(parents=True, exist_ok=True)
    row.to_csv(log_file, mode="a", header=not log_file.exists(), index=False)
    shown = log_file.relative_to(V3_DIR) if log_file.is_relative_to(V3_DIR) else log_file
    print(f"logged to {shown}: {computed} cells, {seconds / 60:.1f} min, commit {commit}")
