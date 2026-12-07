# tools/version.py
# Which code and packages made a result: written into every result file, so a number can always be traced.
# tools/make_colab_zip.py puts the code version into the zip, because Kaggle has no git history.

import os
import subprocess
import sys
from importlib import metadata

import config as C

VERSION_FILE = "code_version.txt"
PACKAGES = ("torch", "transformers", "sentence-transformers", "ultralytics", "mediapipe", "opencv-python", "numpy", "peft")


def code_version() -> str:
    """The git commit, with "+changes" when files differ from it."""
    path = os.path.join(C.ROOT, VERSION_FILE)
    if os.path.exists(path):
        with open(path) as f:
            return f.read().strip()
    def git(*args):
        return subprocess.run(["git", "-C", C.ROOT, *args], capture_output=True, text=True, check=True).stdout.strip()
    try:
        return git("rev-parse", "--short", "HEAD") + ("+changes" if git("status", "--porcelain") else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def made_with() -> dict:
    out = {"code": code_version(), "python": sys.version.split()[0]}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return out
