#!/usr/bin/env python
"""kaggle-asr audio preparation and subtitle relocation.

Compress mode (default): turn source audio/video into small Whisper-friendly
files, give every track an ASCII name, and record the original names:

    python prep_audio.py <source-dir> <staging-dir> [--bitrate 64k] [--recursive]

Relocate mode: copy pulled `.lrc` subtitles next to the source files:

    python prep_audio.py --relocate <lrc-dir> <target-dir>

ffmpeg is resolved by paths.py (override with the FFMPEG environment variable).
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

try:
    from paths import FFMPEG
except ImportError:  # running as a plain file without the folder on sys.path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from paths import FFMPEG

AUDIO_EXT = {".mp3", ".m4a", ".wav", ".flac", ".ogg", ".opus", ".aac",
             ".mp4", ".mkv", ".mov", ".webm", ".avi"}


def _walk(src_dir: Path, recursive: bool):
    it = src_dir.rglob("*") if recursive else src_dir.iterdir()
    return [p for p in it if p.is_file() and p.suffix.lower() in AUDIO_EXT]


def compress(src_dir: Path, dst_dir: Path, bitrate: str,
             skip_pat: str = "", recursive: bool = False) -> int:
    if not src_dir.is_dir():
        print(f"Source directory not found: {src_dir}")
        return 1
    dst_dir.mkdir(parents=True, exist_ok=True)
    for p in dst_dir.iterdir():
        if p.is_file():
            p.unlink()
        elif p.is_dir():
            shutil.rmtree(p, ignore_errors=True)

    allf = _walk(src_dir, recursive)
    if skip_pat:
        rx = re.compile(skip_pat, re.IGNORECASE)
        skipped = [p for p in allf if rx.search(p.name)]
        allf = [p for p in allf if not rx.search(p.name)]
        if skipped:
            print(f"Skipped {len(skipped)} file(s) matching --skip "
                  f"({', '.join(p.name[:20] for p in skipped[:3])}...)")

    # Group by path stem and keep one file per group: prefer mp3, otherwise the
    # smallest file. This keeps `name.mp3` + `name.wav` from becoming two tracks.
    groups: dict[str, list[Path]] = {}
    for p in allf:
        key = str(p.relative_to(src_dir).with_suffix("")) if recursive else p.stem
        groups.setdefault(key, []).append(p)
    srcs, dropped = [], 0
    for _, cands in groups.items():
        mp3 = [c for c in cands if c.suffix.lower() == ".mp3"]
        chosen = min(mp3 or cands, key=lambda p: p.stat().st_size)
        srcs.append(chosen)
        dropped += len(cands) - 1
    srcs.sort(key=lambda p: str(p.relative_to(src_dir)) if recursive else p.name)
    if not srcs:
        print("No audio or video files found")
        return 1
    note = f", {dropped} duplicate(s) skipped" if dropped else ""
    print(f"Input: {len(srcs)} file(s){note}\n")

    mapping, tin, tout = {}, 0, 0
    t0 = time.time()
    for i, sp in enumerate(srcs, 1):
        label = str(sp.relative_to(src_dir)) if recursive else sp.name
        dst = dst_dir / f"track{i:02d}.mp3"
        cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
               "-i", str(sp), "-vn", "-map_metadata", "-1",
               "-ar", "16000", "-ac", "1",
               "-c:a", "libmp3lame", "-b:a", bitrate, str(dst)]
        r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        if r.returncode != 0:
            print(f"  !! failed {dst.name}: {(r.stderr or '').strip()[:300]}")
            return 1
        a, b = sp.stat().st_size, dst.stat().st_size
        tin += a
        tout += b
        mapping[dst.name] = label
        print(f"  [{i}/{len(srcs)}] {a/1048576:7.2f} MB -> {b/1048576:6.2f} MB  "
              f"-{100*(1-b/a):.0f}%   {label[:44]}")

    (dst_dir / "mapping.json").write_text(
        json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nTotal {tin/1048576:.2f} MB -> {tout/1048576:.2f} MB "
          f"({100*tout/tin:.0f}%)  in {time.time()-t0:.1f}s")
    print(f"Output: {dst_dir}")
    return 0


def relocate(src_dir: Path, dst_dir: Path) -> int:
    lrcs = sorted(p for p in src_dir.rglob("*.lrc"))
    if not lrcs:
        print(f"No .lrc files under {src_dir}")
        return 1
    dst_dir.mkdir(parents=True, exist_ok=True)
    ok = 0
    for p in lrcs:
        t = dst_dir / p.name
        shutil.copy2(p, t)
        if t.exists() and t.stat().st_size == p.stat().st_size:
            ok += 1
            print(f"  OK  {t.stat().st_size/1024:6.1f} KB  {t.name[:56]}")
        else:
            print(f"  !!  size mismatch: {t.name}")
    print(f"\nCopied {ok}/{len(lrcs)}  ->  {dst_dir}")
    return 0 if ok == len(lrcs) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="kaggle-asr audio preparation / relocation")
    ap.add_argument("--relocate", action="store_true", help="relocation mode")
    ap.add_argument("src", help="compress: source folder; relocate: folder with .lrc files")
    ap.add_argument("dst", help="compress: staging folder; relocate: target folder")
    ap.add_argument("--bitrate", default="64k", help="mp3 bitrate (default: 64k)")
    ap.add_argument("--skip", default="",
                    help="regex: skip files whose name matches (bonus tracks, loops, ...)")
    ap.add_argument("--recursive", action="store_true",
                    help="compress: also scan subfolders (conflicting versions are still deduplicated)")
    a = ap.parse_args()
    if a.relocate:
        return relocate(Path(a.src), Path(a.dst))
    return compress(Path(a.src), Path(a.dst), a.bitrate, a.skip, a.recursive)


if __name__ == "__main__":
    sys.exit(main())
