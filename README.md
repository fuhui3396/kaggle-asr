# kaggle-asr

Batch speech-to-text on Kaggle's free **T4 ×2** GPUs with
[Faster-Whisper](https://github.com/SYSTRAN/faster-whisper). Point it at a folder
of audio or video files and it produces one `.lrc` subtitle file per input, ready
for any player that understands LRC.

It is resume-safe: every track is written as soon as it finishes, and a rerun
skips tracks that already have output. Measured throughput is **5.6–6.7× realtime**
(51.5 min of audio in 9.2 min, 93.5 min in 14 min) with both T4s.

The kernel runs the upstream
[TransWithAI/Faster-Whisper-TransWithAI-ChickenRice](https://github.com/TransWithAI/Faster-Whisper-TransWithAI-ChickenRice)
source as-is, with two small post-clone patches: decoding parameters in
`generation_config.json5`, and word-timestamp sentence splitting in `infer.py`.

## How it works

1. `prep_audio.py` converts every source file to **16 kHz mono 64 kbps mp3**
   (Whisper's native front end, so recognition quality is unchanged and the
   upload is ~80% smaller), renames tracks to ASCII `trackNN.mp3`, and writes
   `mapping.json` with the original names.
2. The staging folder becomes a private Kaggle dataset.
3. `kaggle_pipe.py push` points `kernel-metadata.json` at that dataset and pushes
   the notebook.
4. The notebook downloads the model, transcribes all tracks in parallel across the
   two GPUs, restores the original file names, and zips the output.
5. `kaggle_ctl.py pull` downloads the subtitles.
6. `prep_audio.py --relocate` copies them next to the source files.

## Requirements

- Python 3.10+ and `pip install -U kaggle` (or `pip install -r requirements.txt`)
- `ffmpeg` on `PATH` (or set `FFMPEG` to its full path)
- A Kaggle account. **Phone verification is required** before `NvidiaTeslaT4` can
  be selected, otherwise the kernel only offers CPU/P100.
- `kaggle auth login` once; credentials are stored in `~/.kaggle/credentials.json`.

## Quick start

```bash
# one-time
pip install -U kaggle
kaggle auth login

# tell the scripts your Kaggle username (or set KAGGLE_KERNEL instead)
export KAGGLE_USER=your-kaggle-username        # PowerShell: $env:KAGGLE_USER="..."

# 1. compress + rename + mapping.json
python scripts/kaggle_pipe.py prep ep01 --src "/path/to/ep01"

# 2. upload the dataset (must cd into the folder and use a relative path)
cd data/ep01-audio
python -m kaggle datasets create -t -p .
cd ../..

# 3. push the notebook
python scripts/kaggle_pipe.py push ep01

# 4. wait for the run
python scripts/kaggle_ctl.py status --wait 900

# 5. pull the subtitles
python scripts/kaggle_ctl.py pull -p out --pattern ".*\.lrc$"

# 6. put them next to the source files
python scripts/prep_audio.py --relocate out "/path/to/ep01"
```

`ep01` is any lowercase ASCII identifier. It becomes the dataset slug
`<user>/ep01-audio` and the folder `data/ep01-audio`.

To reuse a dataset, upload a new version instead of creating it:

```bash
cd data/ep01-audio
python -m kaggle datasets version -t -p . -m "new tracks"
```

## Configuration

Every script reads its settings from the environment through
`scripts/paths.py`. There are no machine-specific defaults.

| Variable | Meaning | Default |
|---|---|---|
| `KAGGLE_USER` | Kaggle username | prefix of the kernel slug |
| `KAGGLE_KERNEL` | Kernel slug `user/kernel-slug` | `id` in `kernel-metadata.json` |
| `KAGGLE_PYTHON` | Interpreter used for the Kaggle CLI | the one running the script |
| `KAGGLE_EXE` | Path to a `kaggle` executable | `<KAGGLE_PYTHON> -m kaggle` |
| `KAGGLE_WORK` | Folder with the notebook and kernel metadata | repository root |
| `KAGGLE_SRC_ROOT` | Folder with one subfolder per work | unset; `prep` then needs `--src` |
| `KAGGLE_PROXY` | HTTP(S) proxy for the Kaggle CLI | inherit system settings |
| `FFMPEG` | ffmpeg executable | `ffmpeg` on `PATH` |

If your system exports a SOCKS proxy (`socks5h://...`), the Kaggle CLI fails with
`InvalidSchema: Missing dependencies for SOCKS support`. Set `KAGGLE_PROXY` to an
`http://` proxy instead of editing every command.

## Choosing a model

Set `MODEL_REPO` and `TASK` before running the notebook (add an `os.environ` cell,
or edit the defaults in section 3).

| `MODEL_REPO` | Language | `TASK` | Output |
|---|---|---|---|
| `TransWithAI/whisper-ja-1.5B-ct2` (default) | Japanese | `transcribe` | Japanese text |
| `TransWithAI/whisper-ja-1.5B-ct2` | Japanese | `translate` | **English** text |
| `chickenrice0721/whisper-large-v2-translate-zh-v0.2-st-ct2` | Japanese → Chinese | `translate` | Chinese text |

Important: `task=translate` on a transcription model gives **English**, not
Chinese. For Chinese output use the `chickenrice0721` translate model. The
notebook works with any model that ships CTranslate2 weights and the upstream
`download_models.py` helper.

### Notebook options

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_REPO` | `TransWithAI/whisper-ja-1.5B-ct2` | Hugging Face model |
| `LANGUAGE` | `ja` | ISO language code written to `generation_config` |
| `REPO_REF` | `v1.10` | Upstream git tag |
| `BEAM_SIZE` | `5` | Decoding beam |
| `COND_PREV` | `1` | `condition_on_previous_text` |
| `COMPUTE_TYPE` | `int8_float16` | CTranslate2 compute type (`float16` on A100/H100) |
| `TASK` | `transcribe` | `transcribe` or `translate` |
| `LRC_SUFFIX` | `.lrc` | e.g. `.ja.lrc` to keep a language marker in the name |
| `SPLIT_LONG_SEGMENTS` | `1` | Split long Whisper segments at punctuation using word timestamps |
| `SPLIT_MAX_CHARS` | `28` | Max characters per split segment (Japanese source text) |
| `SPLIT_MAX_DURATION_MS` | `6000` | Max duration per split segment (milliseconds) |

Why pin `v1.10`: from v1.9 upstream defaults to `beam_size=1` and no previous
context (greedy decoding), while v1.10 adds a 30 s smart VAD split. v1.8 splits
too coarsely (>20 s segments double) and aligns worse. The notebook keeps the
fine split and patches the decoding parameters back to beam 5 + context.

### Long subtitle lines

Whisper's `smart_split_with_vad` chunks audio up to 30 seconds, and continuous
speech with no VAD pause often becomes one 20–30 s segment. Written as a single
LRC line, that can be 100+ characters and stay on screen for half a minute.
The notebook also patches `infer.py` to enable `word_timestamps=True` and split
each segment into separate LRC lines: sentence-ending punctuation always splits,
and pieces longer than `SPLIT_MAX_CHARS` (default 28) or
`SPLIT_MAX_DURATION_MS` (default 6000 ms) split at commas or word boundaries.
Timestamps come from the word timings, so each line starts when its words are
spoken. Set `SPLIT_LONG_SEGMENTS=0` to restore the upstream one-line-per-segment
behaviour. Each line keeps an empty clear-marker timestamp at its end, so players
can hide the subtitle during silence.

## Repository layout

```
.
├── asr.ipynb                    # Kaggle notebook (kernel code file)
├── kernel-metadata.example.json # copy/fill; push creates kernel-metadata.json
├── scripts/
│   ├── paths.py                 # shared settings, all env-overridable
│   ├── prep_audio.py            # compress + ASCII names + mapping.json; --relocate
│   ├── kaggle_pipe.py           # prep / push
│   └── kaggle_ctl.py            # status / log / pull
├── docs/PITFALLS.md             # hard-won failures and their fixes
├── docs/PITFALLS.zh-CN.md       # same, in Chinese
├── SKILL.md                     # instructions for a coding agent
├── SKILL.zh-CN.md               # same, in Chinese
├── README.zh-CN.md              # Chinese README
└── LICENSE
```

`data/`, `out/`, `*.lrc` and credentials are git-ignored.

## Batching several works

Put multiple works into one dataset to pay the model-download cost only once.
Use a flat layout with a prefix, because the Kaggle CLI skips subfolders by
default:

```
/kaggle/input/<dataset>/
├── ep01__track01.mp3
├── ep01__track02.mp3
├── ep02__track01.mp3
└── mapping.json        # keys are also prefixed: "ep01__track01.mp3": "original name.mp3"
```

The notebook groups tracks by the `__` prefix and restores names per work.

## Quota and cost

`python -m kaggle quota` shows the weekly GPU allowance: **30 h/week, reset
Saturday 00:00 UTC**, billed in 30-minute units, single session max 9 h.
The account can have at most **2 GPU sessions at once**, and queued sessions
count. See [docs/PITFALLS.md](docs/PITFALLS.md) before debugging a stuck run.

## Use as an agent skill

`SKILL.md` describes the same workflow for a coding agent (a Chinese copy is
`SKILL.zh-CN.md`). To install it, copy or symlink this folder into your agent's
skills directory, for example `~/.config/opencode/skills/kaggle-asr/` or
`~/.claude/skills/kaggle-asr/`. The scripts are self-contained; they call each
other by absolute path.

## License

MIT. The upstream transcription repository has its own license; this project
does not redistribute it.
