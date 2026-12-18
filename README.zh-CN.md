# kaggle-asr

> 英文主文档：[README.md](README.md)。技能中文版：[SKILL.zh-CN.md](SKILL.zh-CN.md)；
> 坑清单中文版：[docs/PITFALLS.zh-CN.md](docs/PITFALLS.zh-CN.md)。

用 Kaggle 免费 **T4 ×2** GPU 跑 Faster-Whisper，把一整个文件夹的音频/视频批量转成
字幕：每个输入文件产出一个同名 `.lrc`，可断点续跑（已完成的轨会自动跳过）。

实测 **5.6–6.7× 实时**：51.5 分钟音频 9.2 分钟跑完，93.5 分钟音频 14 分钟跑完。

notebook 直接跑上游
[TransWithAI/Faster-Whisper-TransWithAI-ChickenRice](https://github.com/TransWithAI/Faster-Whisper-TransWithAI-ChickenRice)
源码，只在 clone 后做两处小补丁：给 `generation_config.json5` 打解码参数补丁，
并给 `infer.py` 打词级时间戳拆句补丁。

## 流程

1. `prep_audio.py` 把源文件压成 **16 kHz mono 64 kbps mp3**（Whisper 原生前端，
   识别质量不变，上传体积约 -80%），重命名成 ASCII `trackNN.mp3`，并写
   `mapping.json` 记录原名。
2. staging 目录上传成私有 Kaggle dataset。
3. `kaggle_pipe.py push` 把 `kernel-metadata.json` 指向该数据集并推 notebook。
4. notebook 下载模型，两张 T4 并行转录，恢复原文件名并打 zip。
5. `kaggle_ctl.py pull` 拉回字幕。
6. `prep_audio.py --relocate` 把字幕归位到源文件旁边。

## 依赖

- Python 3.10+，`pip install -U kaggle`
- `ffmpeg` 在 `PATH`（或用 `FFMPEG` 指定全路径）
- Kaggle 账号：**必须过手机验证**，否则选不到 `NvidiaTeslaT4`
- 执行一次 `kaggle auth login`（凭据写入 `~/.kaggle/credentials.json`）

## 快速开始

```bash
# 一次性
pip install -U kaggle
kaggle auth login

# 告诉脚本你的 Kaggle 用户名（也可改用 KAGGLE_KERNEL）
export KAGGLE_USER=your-kaggle-username        # PowerShell: $env:KAGGLE_USER="..."

# 1. 压缩 + ASCII 化 + mapping.json
python scripts/kaggle_pipe.py prep ep01 --src "/path/to/ep01"

# 2. 上传数据集（必须进目录并用相对路径）
cd data/ep01-audio
python -m kaggle datasets create -t -p .
cd ../..

# 3. 推 kernel
python scripts/kaggle_pipe.py push ep01

# 4. 等结果
python scripts/kaggle_ctl.py status --wait 900

# 5. 拉字幕
python scripts/kaggle_ctl.py pull -p out --pattern ".*\.lrc$"

# 6. 归位
python scripts/prep_audio.py --relocate out "/path/to/ep01"
```

`ep01` 可换成任意小写 ASCII 标识，会变成数据集 slug `<user>/ep01-audio` 和目录
`data/ep01-audio`。数据集已存在时改用
`python -m kaggle datasets version -t -p . -m "new tracks"`。

## 配置

所有脚本通过 `scripts/paths.py` 读环境变量，没有任何本机写死值。

| 变量 | 含义 | 默认 |
|---|---|---|
| `KAGGLE_USER` | Kaggle 用户名 | kernel slug 的前缀 |
| `KAGGLE_KERNEL` | kernel slug `user/kernel-slug` | `kernel-metadata.json` 的 `id` |
| `KAGGLE_PYTHON` | 调 Kaggle CLI 的解释器 | 当前解释器 |
| `KAGGLE_EXE` | `kaggle` 可执行文件 | `<KAGGLE_PYTHON> -m kaggle` |
| `KAGGLE_WORK` | notebook 与 kernel metadata 所在目录 | 仓库根目录 |
| `KAGGLE_SRC_ROOT` | 每个作品一个子目录的源根目录 | 未设置；此时 `prep` 需要 `--src` |
| `KAGGLE_PROXY` | Kaggle CLI 的 HTTP(S) 代理 | 继承系统设置 |
| `FFMPEG` | ffmpeg 可执行文件 | `PATH` 里的 `ffmpeg` |

系统代理若是 `socks5h://...`，Kaggle CLI 会抛
`InvalidSchema: Missing dependencies for SOCKS support`；此时把 `KAGGLE_PROXY`
设成 `http://` 代理，而不是去改每一条命令。

## 模型选择

在 notebook 里设 `MODEL_REPO` 和 `TASK`（加一个 `os.environ` cell，或改第 3 节的默认值）。

| `MODEL_REPO` | 语种 | `TASK` | 产物 |
|---|---|---|---|
| `TransWithAI/whisper-ja-1.5B-ct2`（默认） | 日语 | `transcribe` | 日文 |
| `TransWithAI/whisper-ja-1.5B-ct2` | 日语 | `translate` | **英文** |
| `chickenrice0721/whisper-large-v2-translate-zh-v0.2-st-ct2` | 日→中 | `translate` | 中文 |

注意：转录模型上的 `task=translate` 出的是**英文**，不是中文；要中文必须换
`chickenrice0721` 那个翻译模型。

notebook 其他参数：`LANGUAGE`（默认 `ja`）、`REPO_REF`（`v1.10`）、
`BEAM_SIZE`（5）、`COND_PREV`（1）、`COMPUTE_TYPE`（`int8_float16`）、
`LRC_SUFFIX`（`.lrc`，可设 `.ja.lrc` 保留语种标记）、`SPLIT_LONG_SEGMENTS`（1）、
`SPLIT_MAX_CHARS`（28）、`SPLIT_MAX_DURATION_MS`（6000）。

为什么锁 `v1.10`：v1.9 起上游默认 `beam_size=1` + 关上下文（贪心解码），
v1.10 又加了 30 秒智能 VAD 切分；v1.8 切分太粗（>20 秒长条翻倍）对齐更差。
notebook 保留 v1.10 的细切分，再用 config 补丁把 beam/上下文调回 5 / True。

### 超长字幕行拆句

Whisper 的 `smart_split_with_vad` 按最多 30 秒切块，连续说话没有 VAD 停顿时
常常整段变成一个 20–30 秒的 segment；写成一条 LRC 就是 100 多字、在屏幕上挂
半分钟。notebook 同时给 `infer.py` 打补丁：开启 `word_timestamps=True`，按标点
把长段拆成多条 LRC——句末标点（`。！？…`）必切，仍超过 `SPLIT_MAX_CHARS`
（默认 28 字）或 `SPLIT_MAX_DURATION_MS`（默认 6000 ms）时再按逗号或词边界切；
时间戳取词级起止时间，每句从实际开口时间开始显示。设 `SPLIT_LONG_SEGMENTS=0`
可恢复上游「一段一行」的行为。每行末尾仍保留空的清屏时间戳，静音期播放器可以
及时隐藏字幕。

## 批量处理多部作品

一部作品一个 kernel 会反复下载模型、还占 GPU 会话名额；把多部塞进一个 dataset，
用扁平前缀布局（Kaggle CLI 默认跳过子目录）：

```
/kaggle/input/<dataset>/
├── ep01__track01.mp3
├── ep01__track02.mp3
├── ep02__track01.mp3
└── mapping.json        # 键同样带前缀
```

notebook 按 `__` 前缀分组，逐部恢复原名。

## 配额

`python -m kaggle quota`：**30 h/周**，周六 00:00 UTC 重置，按 30 分钟计费，
单会话上限 9 h。账号同时最多 **2 个 GPU 会话**（排队中的也算）。
遇到卡住先看 [docs/PITFALLS.md](docs/PITFALLS.md)，不要反复删推。

## 作为 agent 技能使用

`SKILL.md` 是给编码 agent 的同款操作说明。把整个目录复制或软链到技能的 skills
目录即可，例如 `~/.config/opencode/skills/kaggle-asr/` 或
`~/.claude/skills/kaggle-asr/`。脚本之间用绝对路径调用，不依赖当前工作目录。

## 许可

MIT。上游转录仓库有自己的许可证，本项目不转分发它的代码。
