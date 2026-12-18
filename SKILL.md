---
name: kaggle-asr
description: Batch speech-to-text on Kaggle's free T4 x2 GPUs with Faster-Whisper, producing one .lrc subtitle per audio/video file; also covers dataset/kernel push, status polling, pulling output, and GPU quota. Use when asked to transcribe audio or video, generate LRC subtitles, run Whisper on Kaggle, check Kaggle GPU quota, or debug a stuck Kaggle kernel. Also triggers on 转录音频/视频, 生成字幕, 跑 Kaggle 转录, 查 Kaggle quota, 推 kernel.
---

# Kaggle ASR

> Chinese version: [SKILL.zh-CN.md](SKILL.zh-CN.md)

Transcribe a folder of audio or video files with Faster-Whisper on Kaggle's free
**T4 ×2** GPUs. One `.lrc` subtitle per input, resume-safe, ~6× realtime.

Everything lives in this repository:

```
scripts/paths.py         shared settings; every value is env-overridable
scripts/prep_audio.py    compress + ASCII names + mapping.json; --relocate output
scripts/kaggle_pipe.py   prep <name> (prepare a dataset) / push <name> (push kernel)
scripts/kaggle_ctl.py    status / log / pull
asr.ipynb                the Kaggle notebook (kernel code file)
kernel-metadata.example.json
docs/PITFALLS.md         full failure/cause/fix catalogue
```

Run scripts as `python scripts/<name>.py`. They call each other by absolute path,
so the current working directory does not matter.

## Prerequisites (once per machine)

| Item | How |
|---|---|
| Python 3.10+ | any interpreter |
| Kaggle CLI | `python -m pip install -U kaggle` |
| Kaggle login | `python -m kaggle auth login` (writes `~/.kaggle/credentials.json`) |
| Phone verification | required on the Kaggle account, otherwise `NvidiaTeslaT4` is unavailable |
| ffmpeg | on `PATH`, or set `FFMPEG` to the executable |
| Username | `KAGGLE_USER=your-name`, or set `KAGGLE_KERNEL` |

Environment variables are read by `scripts/paths.py`:

| Variable | Default | Purpose |
|---|---|---|
| `KAGGLE_USER` | prefix of the kernel slug | dataset/kernel owner |
| `KAGGLE_KERNEL` | `id` in `kernel-metadata.json` | kernel slug |
| `KAGGLE_PYTHON` | current interpreter | interpreter for the Kaggle CLI |
| `KAGGLE_WORK` | repository root | folder with notebook + kernel metadata |
| `KAGGLE_SRC_ROOT` | unset | folder with one subfolder per work |
| `KAGGLE_PROXY` | unset | HTTP(S) proxy for the CLI |
| `FFMPEG` | `ffmpeg` on PATH | ffmpeg executable |

Do not force a SOCKS proxy (`socks5h://`): the Kaggle CLI raises
`InvalidSchema`. Set `KAGGLE_PROXY` to an `http://` proxy when one is needed.

## Workflow

### 1. Prepare the staging dataset

```bash
python scripts/kaggle_pipe.py prep <name> --src <source-folder>
```

`<name>` is a lowercase ASCII identifier (`ep01`, `interview-2026`, ...). The
command compresses every audio/video file to 16 kHz mono 64k mp3, writes
`trackNN.mp3` + `mapping.json` to `data/<name>-audio/`, and creates
`dataset-metadata.json`. Use `--yes` to overwrite existing tracks, `--skip REGEX`
to drop bonus/loop files, `--recursive` to scan subfolders. Without `--src` it
looks for `<KAGGLE_SRC_ROOT>/<name>`.

### 2. Upload the dataset

```bash
cd data/<name>-audio
python -m kaggle datasets create -t -p .
```

`-t` is mandatory; without it the CLI treats JSON as tabular data and hangs.
Always `cd` into the folder and use `-p .`; absolute Windows paths break the CLI.
If the dataset already exists, use `datasets version -t -p . -m "..."`.

### 3. Push the kernel

```bash
python scripts/kaggle_pipe.py push <name>
```

This creates `kernel-metadata.json` from the example if needed, sets
`dataset_sources` to exactly one dataset, forces `machine_shape: NvidiaTeslaT4`,
and runs `kaggle kernels push -p .`. A push creates a new version and preempts a
running version; do not push twice.

### 4. Wait

```bash
python scripts/kaggle_ctl.py status --wait 900
```

Kaggle does not stream logs while a kernel runs; poll the state instead.
Normal runs take 5–15 minutes (model download ~6 min, transcription ~9 min per
51 minutes of audio). `COMPLETE` / `ERROR` / `CANCEL` are terminal.

### 5. Inspect and pull

```bash
python scripts/kaggle_ctl.py log --pattern "Traceback|rc=|restored|total"
python scripts/kaggle_ctl.py pull -p out --pattern ".*\.lrc$"
```

`--file-pattern` takes a **regex**, not a glob. Output is downloaded under `out/`.

### 6. Relocate subtitles

```bash
python scripts/prep_audio.py --relocate out <source-folder>
```

Subtitles must sit next to the source files with the same stem (`.lrc`, or
`.ja.lrc` when `LRC_SUFFIX=.ja.lrc`).

## Choosing a model

Set these in the notebook (an `os.environ` cell or the defaults in section 3):

| `MODEL_REPO` | `TASK` | Output |
|---|---|---|
| `TransWithAI/whisper-ja-1.5B-ct2` (default) | `transcribe` | Japanese text |
| `chickenrice0721/whisper-large-v2-translate-zh-v0.2-st-ct2` | `translate` | Chinese text |

`task=translate` on a transcription model produces **English**, not Chinese. The
notebook also accepts `LANGUAGE` (default `ja`), `REPO_REF` (default `v1.10`),
`BEAM_SIZE` (5), `COND_PREV` (1), `COMPUTE_TYPE` (`int8_float16`),
`LRC_SUFFIX` (`.lrc`), `SPLIT_LONG_SEGMENTS` (1), `SPLIT_MAX_CHARS` (28), and
`SPLIT_MAX_DURATION_MS` (6000).

The notebook also patches `infer.py` after cloning: with word timestamps enabled
it splits long Whisper segments at punctuation into separate LRC lines (default
max 28 Japanese characters / 6 s per line), instead of writing one 100+ character
line for a 20–30 s segment. Set `SPLIT_LONG_SEGMENTS=0` to disable it.

## Hard rules

1. **`datasets create/version` needs `-t`**, or the CLI deadlocks converting JSON.
2. **`cd` into the dataset folder and use `-p .`**; drive-letter paths produce
   `F_/...` phantom paths.
3. **`machine_shape` must be `NvidiaTeslaT4`.** `enable_gpu: true` alone falls
   back to P100, which cannot run the default cu128 images.
4. **T4 ×2 means two GPUs.** Parallelism is expected, not a mistake.
5. **Only one dataset per kernel.** Multiple `mapping.json` files conflict; the
   notebook handles many works only through a flat, prefixed batch layout inside
   one dataset (`ep01__track01.mp3` + prefixed `mapping.json`).
6. **At most 2 GPU sessions per account, queued included.** A push is rejected
   when both slots are busy; stop/delete one and wait 1–2 minutes.
7. **Pin `REPO_REF=v1.10`** and keep the beam/context patch; v1.9+ defaults to
   greedy decoding and no context.
8. **Pin `onnxruntime-gpu==1.23.0`**; newer builds expect CUDA 13 and silently
   fall back to CPU VAD.
9. **`--file-pattern` is a regex.**
10. **Clone the upstream repo into `/kaggle/temp`**, never `/kaggle/working`,
    which is uploaded as notebook output.

The full catalogue with causes and diagnostics is in `docs/PITFALLS.md`.
