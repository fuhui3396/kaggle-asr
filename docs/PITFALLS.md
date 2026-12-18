# Pitfalls and fixes

> Chinese version: [PITFALLS.zh-CN.md](PITFALLS.zh-CN.md)

These are failures met while running this pipeline on Kaggle, in the order they
usually appear. Every item includes the symptom, the real cause and the fix.

| # | Symptom | Cause / fix |
|---|---|---|
| 1 | `--help` works but every API call fails | The system proxy is exported as `socks5h://`; the Kaggle CLI raises `InvalidSchema: Missing dependencies for SOCKS support`. Set `KAGGLE_PROXY=http://host:port`. |
| 2 | `datasets create` hangs for 10+ minutes with 0 connections, 0% CPU | The CLI treats `.json` as tabular data and tries to convert it to CSV. Add **`-t` / `--keep-tabular`**. |
| 3 | CLI says the path does not exist and creates `F_/...` in temp | Windows drive-letter paths break the CLI's temp-path join. `cd` into the dataset folder and use `-p .`. |
| 4 | `SSLError` through the proxy, direct connection works | TLS flapping of the proxy node. Change node/proxy; do not fall back to a direct connection (upload is much slower). |
| 5 | Output contains hundreds of `.git/hooks/*` files and `kernels output` stalls | The repo was cloned into `/kaggle/working`, which is uploaded as notebook output. Clone into `/kaggle/temp` (the notebook already does). |
| 6 | `NameError: name 'json' is not defined` | A later cell uses a module that only an earlier cell imported. `compile()` does not catch this; run the notebook top to bottom or check undefined names before pushing. |
| 7 | `pull --file-pattern '*.lrc'` → `nothing to repeat` | `--file-pattern` is a **regex**, not a glob. Use `.*\.lrc$`. |
| 8 | Expected Chinese but got English | `task=translate` on a transcription model is Whisper's **English translation**. For Chinese use a dedicated translate model (`chickenrice0721/whisper-large-v2-translate-zh-v0.2-st-ct2`). |
| 9 | T4 run crashes while picking a compute type | T4 is compute capability 7.5 and does not support bfloat16, while some models ship bf16 weights. Set `--compute_type int8_float16` explicitly. |
| 10 | Output gains an extra directory level | `infer.py` derives the output path from `dirname(input)`. Pass files one by one instead of a directory (the notebook does). |
| 11 | Subtitles drift: names change, sentences misheard, >20 s segments | Upstream v1.9 defaults to `beam_size=1` and `condition_on_previous_text=False`. Pin `REPO_REF=v1.10` and patch those two keys back to `5` / `True`. |
| 12 | Every track logs dozens of `Failed to create CUDAExecutionProvider`, VAD is slow | The newest `onnxruntime-gpu` expects CUDA 13 while the image has CUDA 12.8. Pin `onnxruntime-gpu==1.23.0` (GPU VAD: 21 chunks in 1.2 s vs ~21 s on CPU). |
| 13 | `Maximum batch GPU session count of 2 reached`, even when pushing a new version of your own kernel | An account may have **2 concurrent GPU sessions, queued ones included**. Delete/stop a kernel, wait 1–2 minutes, retry. Consequence: update one kernel at a time. |
| 14 | `QUEUED` for 40+ minutes | Free T4 pool congestion, not a configuration or quota problem. The same kernel can start in 8 minutes or 60. Do not delete and re-push repeatedly; that only resets the queue position. |
| 15 | `AssertionError` that CUDA 12 libraries are still missing | Newer images ship `torch 2.11+cu130` and no system `libcublas.so.12`. A `ctypes.CDLL("libcublas.so.12")` check fails although pip installed the library under `dist-packages/nvidia/*/lib`. Check for the file with `glob` and prepend those folders to `LD_LIBRARY_PATH`. |
| 16 | `Authentication required to call the Kaggle API` while `datasets list` still works | The `access_token` in `~/.kaggle/credentials.json` was revoked server-side but its expiration date has not passed, so the CLI does not refresh it. Force a refresh once (it saves the file), then retry. Do not `auth login` again first. |
| 17 | A subtitle line is 100+ characters long and stays on screen for 20–30 s | Whisper's 30 s smart-split chunk with continuous speech becomes one segment. The notebook patches `infer.py` to use `word_timestamps=True` and split segments at punctuation (`split_long_segments`, default `max_chars=28`, `max_duration_ms=6000`). Disable with `SPLIT_LONG_SEGMENTS=0`. |

## T4 × 2 is two GPUs

Kaggle's metadata documents `machine_shape: NvidiaTeslaT4` as **T4 ×2**. Logs
showing `n_gpu 2` and two `Tesla T4, 15360 MiB` devices are normal, not a bonus
allocation.

Both GPUs must be used explicitly: `run_work(..., gpu=...)` writes
`CUDA_VISIBLE_DEVICES` for the subprocess, and the notebook uses
`ThreadPoolExecutor(max_workers=NGPU)` with `NGPU = min(2, torch.cuda.device_count())`.
Six tracks / 99 minutes: ~18–21 minutes on one GPU, ~10–12 minutes on two.

Adding GPUs (or requesting more) does **not** make the queue start sooner; queue
time depends only on pool congestion.

## Version and decoding policy

The notebook clones a pinned upstream tag and patches `generation_config.json5`.
The config keys go through `ChainMap(file_config, config)` into the transcribe
call, so they override the `setdefault()` values in the source.

| Upstream | Decoding | Observed result |
|---|---|---|
| v1.7 | beam 5 + context | Good quality, but no Japanese transcribe or `--task`; unusable here |
| v1.8 | beam 5 + context | Coarse split: >20 s segments 25 → 50, alignment worse, text +1% |
| v1.9 | `beam_size=1`, no context | Greedy decoding; some sentences misheard |
| v1.10 | v1.9 defaults + `smart_split_with_vad` (30 s) | Fine split, **zero >20 s segments**; only decoding quality is missing |
| v1.10 + patch | beam 5 + context | Keeps the fine split and restores text quality; ~25% slower |

Log lines to verify:

```
repo: v1.10 @ bd911ed14bd2
decode: beam_size=5 condition_on_previous_text=True smart_split_with_vad=True language=ja task=translate (--task overrides)
```

To reproduce comparisons: `REPO_REF=v1.8`, or `BEAM_SIZE=1 COND_PREV=0` to get
v1.10's original behaviour.

## Model matrix

| Model | Kind | `task=transcribe` | `task=translate` |
|---|---|---|---|
| `TransWithAI/whisper-ja-1.5B-ct2` | Japanese transcription (1.5B, bf16 weights) | Japanese `.lrc` | **English** (not Chinese) |
| `chickenrice0721/whisper-large-v2-translate-zh-v0.2-st-ct2` | Japanese → Chinese (5000 h, 3.09 GB) | — | Chinese `.lrc` |

Chinese direct output: use the second model with `TASK=translate`. It is often
**faster** than the 1.5B transcription model (8 tracks / 190 min in 14 minutes on
two GPUs) and produces 2–3× more lines because its segmentation is finer. Good
for a literal translation or a fallback, less good for line-by-line subtitle
alignment.

## Batch layout

One dataset can hold several works. The Kaggle CLI skips subfolders by default,
so use a flat, prefixed layout:

```
ep01__track01.mp3
ep01__track02.mp3
ep02__track01.mp3
mapping.json          # keys prefixed the same way
```

One push then transcribes everything, which saves the repeated model download and
avoids occupying the two GPU session slots with several kernels.

## Diagnostics

```bash
# current stage and GPU state
python -m kaggle kernels status user/kernel-slug
python -m kaggle kernels logs user/kernel-slug

# quota and active sessions
python -m kaggle quota
```

The notebook prints, in order: Python/torch/GPU inventory, pip return codes,
`nvidia lib dirs`, `libcublas.so.12 available`, repo revision, decoded parameters,
downloaded model files, work/track inventory, per-track progress, and the final
counts. If a run fails, read the **first** traceback, not the last line.
