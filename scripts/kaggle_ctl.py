#!/usr/bin/env python
"""kaggle-asr control commands: status | log | pull

    python kaggle_ctl.py status [--wait 900]
    python kaggle_ctl.py log [--pattern "Traceback|rc=|OK |Total"]
    python kaggle_ctl.py pull -p out [--pattern ".*\\.lrc$"]

The kernel slug defaults to `KAGGLE_KERNEL`, then to the `id` in
`kernel-metadata.json`. Paths and the optional proxy come from paths.py.
"""
import argparse
import json
import re
import subprocess
import time

from paths import WORK, env as _env, kaggle_cmd, kernel_slug

TERMINAL = ("COMPLETE", "ERROR", "CANCEL")


def _kaggle(args, cwd=None):
    return subprocess.run(kaggle_cmd() + args, cwd=cwd, env=_env(),
                          capture_output=True, text=True, errors="replace")


def cmd_status(a) -> int:
    limit = a.wait or 0
    end = time.time() + limit
    last = None
    while True:
        r = _kaggle(["kernels", "status", a.kernel])
        lines = [x.strip() for x in (r.stdout or "").strip().splitlines() if x.strip()]
        st = lines[-1] if lines else "?"
        if st != last:
            print(time.strftime("%H:%M:%S"), "->", st, flush=True)
            last = st
        if any(k in st.upper() for k in TERMINAL):
            return 0 if "COMPLETE" in st.upper() else 1
        if time.time() >= end:
            print("Not terminal yet; last state:", last)
            return 2
        time.sleep(30)


def cmd_log(a) -> int:
    r = _kaggle(["kernels", "logs", a.kernel])
    raw = (r.stdout or "").strip()
    try:
        arr = json.loads(raw)
        s = "".join(it.get("data", "") for it in arr if isinstance(it, dict))
    except Exception:
        s = raw
    if a.save:
        open(a.save, "w", encoding="utf-8").write(s)
        print(f"Log saved to {a.save} ({len(s)} chars)\n")
    if a.pattern:
        rx = re.compile(a.pattern)
        for ln in s.splitlines():
            if rx.search(ln):
                print(ln.rstrip()[:200])
    else:
        print(s)
    return 0


def cmd_pull(a) -> int:
    args = ["kernels", "output", a.kernel, "-p", a.path]
    if a.pattern:
        # NOTE: --file-pattern takes a regex, not a glob.
        args += ["--file-pattern", a.pattern]
    r = _kaggle(args, cwd=a.cwd)

    print((r.stdout or "")[-2000:])
    if (r.stderr or "").strip():
        print("[stderr]", (r.stderr or "")[-800:])
    return r.returncode


def main() -> int:
    ap = argparse.ArgumentParser(description="kaggle-asr control commands")
    ap.add_argument("action", choices=["status", "log", "pull"])
    ap.add_argument("-k", "--kernel", default=None)
    ap.add_argument("--wait", type=int, default=0, help="status: max seconds to poll")
    ap.add_argument("--pattern", default=None, help="log/pull: regex filter")
    ap.add_argument("--save", default=None, help="log: also write to this file")
    ap.add_argument("-p", "--path", default="out", help="pull: download folder")
    ap.add_argument("--cwd", default=str(WORK),
                    help="pull: working directory (relative paths avoid a CLI quirk on Windows)")
    a = ap.parse_args()
    if not a.kernel:
        a.kernel = kernel_slug()
    return {"status": cmd_status, "log": cmd_log, "pull": cmd_pull}[a.action](a)


if __name__ == "__main__":
    raise SystemExit(main())
