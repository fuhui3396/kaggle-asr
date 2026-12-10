#!/usr/bin/env python
"""kaggle-asr pipeline: prep | push

    python kaggle_pipe.py prep <name> [--src DIR] [--data DIR] [--yes] [--skip REGEX] [--recursive]
    python kaggle_pipe.py push <name> [--user USER] [--kernel SLUG] [--dataset SLUG]

prep  compress the source to 16 kHz mono mp3, rename tracks to ASCII, write
      `mapping.json`, and create `dataset-metadata.json` for the Kaggle CLI.

push  point `kernel-metadata.json` at the uploaded dataset and push the notebook.

`<name>` is any lowercase ASCII identifier you like for the work (`ep01`,
`interview-2026`, `lesson-03`, ...). It becomes the dataset slug
`<user>/<name>-audio` and the folder under `data/`.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import (SRC_ROOT, WORK, env, kaggle_cmd, kaggle_user,  # noqa: E402
                   self_cmd)

DEFAULT_DATA = WORK / "data"
AUDIO_EXT = {".mp3", ".m4a", ".wav", ".flac", ".ogg", ".opus", ".aac",
             ".mp4", ".mkv", ".mov", ".webm", ".avi"}


def _slug(raw: str) -> str:
    """Normalise a work name to a Kaggle-safe slug."""
    s = re.sub(r"[^a-z0-9]+", "-", raw.strip().lower()).strip("-")
    if not s:
        raise SystemExit(
            f"Invalid name {raw!r}: use lowercase ASCII letters, digits and dashes."
        )
    return s


def _find_src(name: str, explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    if SRC_ROOT is None:
        raise SystemExit(
            "No source folder.\n"
            "Pass --src <folder>, or set KAGGLE_SRC_ROOT to a folder that\n"
            f"contains one subfolder per work (looked for {name!r} in it)."
        )
    for cand in (SRC_ROOT / name, SRC_ROOT / name.upper()):
        if cand.is_dir():
            return cand
    raise SystemExit(f"{name!r} not found under {SRC_ROOT}; pass --src explicitly.")


def cmd_prep(a) -> int:
    name = _slug(a.name)
    src = _find_src(name, a.src)
    data_root = Path(a.data).resolve()
    dst = data_root / f"{name}-audio"

    if dst.is_dir() and not a.yes:
        stale = sorted(p.name for p in dst.iterdir()
                       if p.suffix.lower() in AUDIO_EXT)
        if stale:
            print(f"!! {dst} already has {len(stale)} track(s); prep_audio clears it first:")
            print(f"   {stale[:6]}")
            print("   Re-run with --yes to overwrite.")
            return 1

    cmd = self_cmd("prep_audio.py") + [str(src), str(dst)]
    if a.skip:
        cmd += ["--skip", a.skip]
    if a.recursive:
        cmd += ["--recursive"]
    if subprocess.run(cmd, env=env()).returncode != 0:
        return 1

    user = a.user or kaggle_user()
    meta = dst / "dataset-metadata.json"
    if not meta.exists():
        meta.write_text(json.dumps({
            "title": f"{name}-audio",
            "id": f"{user}/{name}-audio",
            "licenses": [{"name": "CC0-1.0"}],
        }, indent=2), encoding="utf-8")
        print(f"Wrote {meta}")

    print(f"\nNext:\n"
          f"  cd \"{dst}\"\n"
          f"  {Path(sys.executable).name} -m kaggle datasets create -t -p .\n"
          f"  {Path(sys.executable).name} \"{Path(__file__).resolve()}\" push {name}")
    return 0


def cmd_push(a) -> int:
    name = _slug(a.name)
    user = a.user or kaggle_user()
    dataset = a.dataset or f"{user}/{name}-audio"

    kmeta = WORK / "kernel-metadata.json"
    example = WORK / "kernel-metadata.example.json"
    if not kmeta.exists():
        if not example.exists():
            print(f"Missing {kmeta} (and no {example.name} to copy)")
            return 1
        kmeta.write_text(example.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"Created {kmeta} from {example.name}")

    cfg = json.loads(kmeta.read_text(encoding="utf-8"))
    slug = (a.kernel or str(cfg.get("id", ""))).strip()
    if not slug or "/" not in slug or "YOUR_USERNAME" in slug.upper():
        slug = f"{user}/{slug.split('/')[-1] or 'chickenrice-asr'}"
    cfg["id"] = slug
    cfg["dataset_sources"] = [dataset]          # exactly one: multiple mapping.json files would clash
    cfg["machine_shape"] = "NvidiaTeslaT4"      # T4 x2; plain enable_gpu would fall back to P100
    cfg["enable_gpu"] = True
    kmeta.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"kernel-metadata.json -> id={slug} dataset_sources=[{dataset}]")

    r = subprocess.run(kaggle_cmd() + ["kernels", "push", "-p", "."],
                       cwd=str(WORK), env=env(), text=True, errors="replace")
    if r.returncode == 0:
        print("\nPushed. Poll with:  python scripts/kaggle_ctl.py status --wait 900")
    return r.returncode


def main() -> int:
    ap = argparse.ArgumentParser(description="kaggle-asr prep/push")
    ap.add_argument("action", choices=["prep", "push"])
    ap.add_argument("name", help="work name, e.g. ep01 (becomes data/<name>-audio)")
    ap.add_argument("--src", default=None, help="prep: source audio/video folder")
    ap.add_argument("--data", default=str(DEFAULT_DATA), help="prep: staging root")
    ap.add_argument("--yes", action="store_true", help="prep: overwrite existing tracks")
    ap.add_argument("--skip", default="",
                    help="prep: regex of filenames to skip (bonus tracks, loops, ...)")
    ap.add_argument("--recursive", action="store_true", help="prep: scan subfolders too")
    ap.add_argument("--user", default=None, help="Kaggle username (default: KAGGLE_USER / kernel id)")
    ap.add_argument("--kernel", default=None,
                    help="push: kernel slug; default keeps the id in kernel-metadata.json")
    ap.add_argument("--dataset", default=None,
                    help="push: dataset slug; default <user>/<name>-audio")
    a = ap.parse_args()
    return {"prep": cmd_prep, "push": cmd_push}[a.action](a)


if __name__ == "__main__":
    sys.exit(main())
