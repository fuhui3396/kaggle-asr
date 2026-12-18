---
name: kaggle-asr
description: Batch speech-to-text on Kaggle's free T4 x2 GPUs with Faster-Whisper, producing one .lrc subtitle per audio/video file; also covers dataset/kernel push, status polling, pulling output, and GPU quota. Use when asked to transcribe audio or video, generate LRC subtitles, run Whisper on Kaggle, check Kaggle GPU quota, or debug a stuck Kaggle kernel. Also triggers on 转录音频/视频, 生成字幕, 跑 Kaggle 转录, 查 Kaggle quota, 推 kernel.
---

# Kaggle ASR（中文版）

> 这是 [SKILL.md](SKILL.md) 的中文版，内容相同。若要让 agent 直接读中文说明，把本文件
> 重命名为 `SKILL.md` 覆盖英文版即可；文件名保持 `SKILL.zh-CN.md` 时它只是一份参考文档。

用 Faster-Whisper 在 Kaggle 免费 **T4 ×2** GPU 上转录一个文件夹的音频或视频。
每个输入产出一个同名 `.lrc` 字幕，可断点续跑，约 **6× 实时**。

所有内容都在本仓库：

```
scripts/paths.py         公共配置；每个值都可用环境变量覆盖
scripts/prep_audio.py    压缩 + ASCII 命名 + mapping.json；--relocate 归位
scripts/kaggle_pipe.py   prep <name>（准备数据集）/ push <name>（推 kernel）
scripts/kaggle_ctl.py    status / log / pull
asr.ipynb                Kaggle notebook（kernel 的 code file）
kernel-metadata.example.json
docs/PITFALLS.zh-CN.md   完整的「症状 / 真因 / 修法」清单
```

脚本用 `python scripts/<name>.py` 运行。脚本之间用绝对路径互相调用，所以当前工作目录
不影响结果。

## 一次性前置（每台机器一次）

| 项 | 做法 |
|---|---|
| Python 3.10+ | 任意解释器 |
| Kaggle CLI | `python -m pip install -U kaggle` |
| Kaggle 登录 | `python -m kaggle auth login`（写入 `~/.kaggle/credentials.json`） |
| 手机验证 | Kaggle 账号必须完成，否则选不到 `NvidiaTeslaT4` |
| ffmpeg | 在 `PATH`，或用 `FFMPEG` 指定可执行文件 |
| 用户名 | `KAGGLE_USER=your-name`，或设置 `KAGGLE_KERNEL` |

`scripts/paths.py` 读取的环境变量：

| 变量 | 默认 | 用途 |
|---|---|---|
| `KAGGLE_USER` | kernel slug 的前缀 | 数据集/kernel 的 owner |
| `KAGGLE_KERNEL` | `kernel-metadata.json` 的 `id` | kernel slug |
| `KAGGLE_PYTHON` | 当前解释器 | 调 Kaggle CLI 的解释器 |
| `KAGGLE_WORK` | 仓库根目录 | notebook 与 kernel metadata 所在目录 |
| `KAGGLE_SRC_ROOT` | 未设置 | 每个作品一个子目录的源根目录 |
| `KAGGLE_PROXY` | 未设置 | Kaggle CLI 的 HTTP(S) 代理 |
| `FFMPEG` | `PATH` 里的 `ffmpeg` | ffmpeg 可执行文件 |

不要强行用 SOCKS 代理（`socks5h://`）：Kaggle CLI 会抛 `InvalidSchema`。需要代理时把
`KAGGLE_PROXY` 设成 `http://` 地址。

## 工作流

### 1. 准备 staging 数据集

```bash
python scripts/kaggle_pipe.py prep <name> --src <source-folder>
```

`<name>` 是任意小写 ASCII 标识（`ep01`、`interview-2026`……）。命令会把每个音频/视频压成
16 kHz mono 64k mp3，写 `trackNN.mp3` + `mapping.json` 到 `data/<name>-audio/`，并生成
`dataset-metadata.json`。`--yes` 覆盖已有 track，`--skip REGEX` 跳过特典/循环等文件，
`--recursive` 扫描子目录。不给 `--src` 时，它找 `<KAGGLE_SRC_ROOT>/<name>`。

### 2. 上传数据集

```bash
cd data/<name>-audio
python -m kaggle datasets create -t -p .
```

`-t` 是必须的；不加的话 CLI 会把 JSON 当表格转换并卡死。一定要 `cd` 进目录并用 `-p .`；
带盘符的绝对路径会破坏 CLI。数据集已存在时改用
`datasets version -t -p . -m "..."`。

### 3. 推 kernel

```bash
python scripts/kaggle_pipe.py push <name>
```

需要时先从示例生成 `kernel-metadata.json`，把 `dataset_sources` 设成**恰好一个**数据集，
强制 `machine_shape: NvidiaTeslaT4`，然后执行 `kaggle kernels push -p .`。
一次 push 会新建版本并顶掉正在跑的版本，不要重复 push。

### 4. 等结果

```bash
python scripts/kaggle_ctl.py status --wait 900
```

kernel 运行期间 Kaggle 不吐日志，只能轮询状态。正常 5–15 分钟
（下模型约 6 分钟，转录约 9 分钟/51 分钟音频）。`COMPLETE` / `ERROR` / `CANCEL` 是终态。

### 5. 查日志、拉产物

```bash
python scripts/kaggle_ctl.py log --pattern "Traceback|rc=|restored|total"
python scripts/kaggle_ctl.py pull -p out --pattern ".*\.lrc$"
```

`--file-pattern` 是**正则**，不是 glob。产物下载到 `out/`。

### 6. 归位字幕

```bash
python scripts/prep_audio.py --relocate out <source-folder>
```

字幕必须和源文件同目录同 stem（`.lrc`；设 `LRC_SUFFIX=.ja.lrc` 时为 `.ja.lrc`）。

## 选择模型

在 notebook 里设置（加一个 `os.environ` cell，或改第 3 节的默认值）：

| `MODEL_REPO` | `TASK` | 产物 |
|---|---|---|
| `TransWithAI/whisper-ja-1.5B-ct2`（默认） | `transcribe` | 日文 |
| `chickenrice0721/whisper-large-v2-translate-zh-v0.2-st-ct2` | `translate` | 中文 |

注意：转录模型上的 `task=translate` 出的是**英文**，不是中文。notebook 还接受
`LANGUAGE`（默认 `ja`）、`REPO_REF`（默认 `v1.10`）、`BEAM_SIZE`（5）、`COND_PREV`（1）、
`COMPUTE_TYPE`（`int8_float16`）、`LRC_SUFFIX`（`.lrc`）、`SPLIT_LONG_SEGMENTS`（1）、
`SPLIT_MAX_CHARS`（28）、`SPLIT_MAX_DURATION_MS`（6000）。

notebook 在 clone 后还会给 `infer.py` 打补丁：开启词级时间戳，按标点把 Whisper 的
长 segment 拆成多条 LRC（默认每行最多 28 个日文字符 / 6 秒），避免 20–30 秒的连续
语音写成一条 100 多字的长行。设 `SPLIT_LONG_SEGMENTS=0` 可关闭。

## 硬约束

1. **`datasets create/version` 必须带 `-t`**，否则 CLI 因 JSON 转 CSV 死锁。
2. **`cd` 进数据集目录并用 `-p .`**；盘符路径会生成 `F_/...` 假路径。
3. **`machine_shape` 必须是 `NvidiaTeslaT4`。** 只写 `enable_gpu: true` 会兜底到 P100，
   跑不动默认的 cu128 镜像。
4. **T4 ×2 就是两张卡。** 看到双卡并行是正常的，不是多给了。
5. **一个 kernel 只挂一个数据集。** 多个 `mapping.json` 会冲突；要一次跑多部，只能把
   多个作品放进同一个数据集，用扁平前缀布局（`ep01__track01.mp3` + 带前缀的
   `mapping.json`）。
6. **一个账号同时最多 2 个 GPU 会话，排队中的也算。** 两个名额都占着时 push 会被拒；
   先停/删一个，等 1–2 分钟再试。
7. **锁 `REPO_REF=v1.10`** 并保留 beam/上下文补丁；v1.9 起上游默认贪心解码 + 关上下文。
8. **钉 `onnxruntime-gpu==1.23.0`**；新版要求 CUDA 13，会静默回退 CPU VAD。
9. **`--file-pattern` 是正则。**
10. **上游仓库 clone 到 `/kaggle/temp`**，绝不能放 `/kaggle/working`，否则会被当成
    notebook 输出整包上传。

完整清单见 [docs/PITFALLS.zh-CN.md](docs/PITFALLS.zh-CN.md)。
