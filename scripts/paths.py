#!/usr/bin/env python
"""Shared configuration for the kaggle-asr scripts.

Nothing here is tied to one machine: every value can be overridden with an
environment variable, and the defaults are derived from this checkout.

    KAGGLE_PYTHON    interpreter used to call the `kaggle` CLI
                     (default: the interpreter running this script)
    KAGGLE_EXE       full path to a kaggle executable
                     (default: `<KAGGLE_PYTHON> -m kaggle`)
    KAGGLE_WORK      kernel directory holding the notebook + kernel metadata
                     (default: the repository root, i.e. this file's parent)
    KAGGLE_KERNEL    kernel slug `user/kernel-slug`
                     (default: `id` from <KAGGLE_WORK>/kernel-metadata.json)
    KAGGLE_USER      Kaggle username (default: prefix of the kernel slug)
    FFMPEG           ffmpeg executable (default: `ffmpeg` on PATH)
    KAGGLE_PROXY     optional HTTP(S) proxy, e.g. `http://127.0.0.1:8080`
                     (leave empty to inherit the system settings)
    KAGGLE_SRC_ROOT  optional folder that holds source audio/video; `prep`
                     looks for <KAGGLE_SRC_ROOT>/<name> when --src is omitted
"""
import json
import os
import shutil
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
WORK = Path(os.environ.get("KAGGLE_WORK", str(SCRIPTS.parent))).resolve()

PYTHON = os.environ.get("KAGGLE_PYTHON", sys.executable)
KAGGLE_EXE = os.environ.get("KAGGLE_EXE", "").strip()
FFMPEG = os.environ.get("FFMPEG", "").strip() or shutil.which("ffmpeg") or "ffmpeg"
PROXY = os.environ.get("KAGGLE_PROXY", "").strip()
SRC_ROOT = Path(os.environ["KAGGLE_SRC_ROOT"]) if os.environ.get("KAGGLE_SRC_ROOT") else None

PLACEHOLDER = "YOUR_USERNAME"


def _read_meta(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def kernel_slug() -> str:
    """Return `user/kernel-slug` from the environment or the kernel metadata."""
    slug = os.environ.get("KAGGLE_KERNEL", "").strip()
    if slug:
        return slug
    for name in ("kernel-metadata.json", "kernel-metadata.example.json"):
        data = _read_meta(WORK / name)
        slug = str(data.get("id", "")).strip()
        if slug and PLACEHOLDER not in slug.upper():
            return slug
    raise SystemExit(
        "Cannot determine the kernel slug.\n"
        "Set KAGGLE_KERNEL=user/kernel-slug, or copy\n"
        f"  {WORK / 'kernel-metadata.example.json'}\n"
        f"to {WORK / 'kernel-metadata.json'} and fill in its `id`."
    )


def kaggle_user() -> str:
    """Return the Kaggle username from the environment or a kernel slug."""
    user = os.environ.get("KAGGLE_USER", "").strip()
    if user:
        return user
    slug = kernel_slug()
    return slug.split("/", 1)[0]


def env() -> dict:
    """Environment for the kaggle CLI.

    Only rewrites the proxy variables when KAGGLE_PROXY is set, so a normal
    machine keeps its own settings. Some systems export a SOCKS proxy as
    `socks5h://...`; the kaggle CLI cannot use that and raises
    `InvalidSchema`, so set KAGGLE_PROXY to an `http://` proxy instead.
    """
    e = os.environ.copy()
    if PROXY:
        e["HTTP_PROXY"] = e["HTTPS_PROXY"] = e["ALL_PROXY"] = PROXY
        e["NO_PROXY"] = e.get("NO_PROXY", "localhost,127.0.0.1")
    e["PYTHONIOENCODING"] = "utf-8"
    return e


def kaggle_cmd() -> list:
    """Full command prefix for the kaggle CLI."""
    if KAGGLE_EXE:
        return [KAGGLE_EXE]
    return [PYTHON, "-m", "kaggle"]


def self_cmd(script: str) -> list:
    """Run another script from this folder with the same interpreter."""
    return [PYTHON, str(SCRIPTS / script)]
