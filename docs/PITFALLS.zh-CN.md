# 坑清单与修法（中文版）

> [PITFALLS.md](PITFALLS.md) 的中文版，内容相同。

以下都是本管线在 Kaggle 上实际踩到的失败，按通常出现的顺序排列。每条包含症状、真因和修法。

| # | 症状 | 真因 / 修法 |
|---|---|---|
| 1 | `--help` 正常，但所有 API 请求都失败 | 系统代理导出成了 `socks5h://`，Kaggle CLI 抛 `InvalidSchema: Missing dependencies for SOCKS support`。设 `KAGGLE_PROXY=http://host:port`。 |
| 2 | `datasets create` 卡十几分钟，0 连接、0% CPU | CLI 把 `.json` 当表格数据，试图转成 CSV。加 **`-t` / `--keep-tabular`**。 |
| 3 | CLI 说路径不存在，并在 temp 里生成 `F_/...` | Windows 盘符路径让 CLI 的 temp 路径拼接出错。`cd` 进数据集目录并用 `-p .`。 |
| 4 | 走代理报 `SSLError`，直连正常 | 代理节点 TLS 抖动。换节点/代理，不要退回直连（上传会慢很多）。 |
| 5 | 产物里混进几百个 `.git/hooks/*`，`kernels output` 卡死 | 仓库 clone 到了 `/kaggle/working`，该目录会被当 notebook 输出上传。clone 到 `/kaggle/temp`（notebook 已这么做）。 |
| 6 | `NameError: name 'json' is not defined` | 后面的 cell 用了只有前面 cell 才 import 的模块。`compile()` 查不出这种错；push 前从上到下跑一遍，或做未定义名检查。 |
| 7 | `pull --file-pattern '*.lrc'` → `nothing to repeat` | `--file-pattern` 是**正则**不是 glob。用 `.*\.lrc$`。 |
| 8 | 想要中文，结果出来是英文 | 转录模型上的 `task=translate` 是 Whisper 的**英译**。要中文必须用专门的翻译模型（`chickenrice0721/whisper-large-v2-translate-zh-v0.2-st-ct2`）。 |
| 9 | T4 上选 compute type 时崩溃 | T4 是算力 7.5，不支持 bfloat16，而有些模型是 bf16 权重。显式设 `--compute_type int8_float16`。 |
| 10 | 产物多套了一层目录 | `infer.py` 用 `dirname(input)` 推输出路径。逐文件传参，不要传目录（notebook 已这么做）。 |
| 11 | 字幕质量飘：人名漂移、句子错听、>20 秒长条 | 上游 v1.9 默认 `beam_size=1` + `condition_on_previous_text=False`。锁 `REPO_REF=v1.10`，再把这两个 key 补成 `5` / `True`。 |
| 12 | 每轨刷几十条 `Failed to create CUDAExecutionProvider`，VAD 很慢 | 最新 `onnxruntime-gpu` 要求 CUDA 13，而镜像只有 CUDA 12.8。钉 `onnxruntime-gpu==1.23.0`（GPU VAD：21 chunks 1.2 秒，CPU 约 21 秒）。 |
| 13 | 明明推的是自己 kernel 的新版本，却报 `Maximum batch GPU session count of 2 reached` | 一个账号同时最多 **2 个 GPU 会话，排队中的也算**。删/停一个 kernel，等 1–2 分钟再试。推论：一次只能更新一个 kernel。 |
| 14 | `QUEUED` 四十多分钟不动 | 免费 T4 池拥堵，不是配置或配额问题。同一个 kernel 可能 8 分钟起跑，也可能 60 分钟。别反复删推，删推只是重置排队位置。 |
| 15 | `AssertionError`：CUDA 12 运行库还是没到位 | 新镜像带 `torch 2.11+cu130`，系统里没有 `libcublas.so.12`。`ctypes.CDLL("libcublas.so.12")` 判不到，但 pip 可能把库装在 `dist-packages/nvidia/*/lib`。改用 `glob` 判文件存在，并把这些目录塞进 `LD_LIBRARY_PATH`。 |
| 16 | `Authentication required to call the Kaggle API`，但 `datasets list` 还能用 | `~/.kaggle/credentials.json` 里的 `access_token` 已被服务端作废，而 `access_token_expiration` 还没到点，CLI 不会自动刷新。强制刷一次（会写盘）再重试；别急着重新 `auth login`。 |
| 17 | 字幕一行 100 多字，在屏幕上挂 20–30 秒 | Whisper 的 30 秒智能切块遇到连续语音会整段输出成一个 segment。notebook 给 `infer.py` 打补丁，开启 `word_timestamps=True` 并按标点拆句（`split_long_segments`，默认 `max_chars=28`、`max_duration_ms=6000`）。设 `SPLIT_LONG_SEGMENTS=0` 可关闭。 |

## T4 × 2 就是两张 GPU

Kaggle 官方 metadata 文档写的是：`machine_shape: NvidiaTeslaT4` = **GPU T4 ×2**。
日志里 `n_gpu 2` + 两张 `Tesla T4, 15360 MiB` 是正常的，不是多给了卡。

两张卡要自己用起来：`run_work(..., gpu=...)` 会给子进程写 `CUDA_VISIBLE_DEVICES`，
notebook 用 `ThreadPoolExecutor(max_workers=NGPU)`，其中
`NGPU = min(2, torch.cuda.device_count())`。
6 轨 / 99 分钟音频：单卡约 18–21 分钟，双卡约 10–12 分钟。

加卡（或申请更多卡）**不会**让你更早起跑；排队长短只跟池子拥堵有关。

## 版本与解码策略

notebook 会 clone 固定 tag，并给 `generation_config.json5` 打补丁。config 里的键会经
`ChainMap(file_config, config)` 进入 transcribe 调用，覆盖源码里 `setdefault()` 的默认值。

| 上游版本 | 解码行为 | 实测结果 |
|---|---|---|
| v1.7 | beam 5 + 带上下文 | 质量好，但没有日文 transcribe 和 `--task`，这里用不了 |
| v1.8 | beam 5 + 带上下文 | 切分粗：>20 秒长条 25 → 50，对齐更差，文字只多 1% |
| v1.9 | `beam_size=1`、关上下文 | 贪心解码，个别句子错听 |
| v1.10 | v1.9 默认 + `smart_split_with_vad`（30 秒） | 切分细，**>20 秒长条 0 条**；只差解码质量 |
| v1.10 + 补丁 | beam 5 + 带上下文 | 保留细切分，文字质量恢复；慢约 25% |

核验日志：

```
repo: v1.10 @ bd911ed14bd2
decode: beam_size=5 condition_on_previous_text=True smart_split_with_vad=True language=ja task=translate (--task overrides)
```

复现对比：`REPO_REF=v1.8`，或 `BEAM_SIZE=1 COND_PREV=0`（等价 v1.10 原版）。

## 模型矩阵

| 模型 | 性质 | `task=transcribe` | `task=translate` |
|---|---|---|---|
| `TransWithAI/whisper-ja-1.5B-ct2` | 日语转录（1.5B，bf16 权重） | 日文 `.lrc` | **英文**（不是中文） |
| `chickenrice0721/whisper-large-v2-translate-zh-v0.2-st-ct2` | 日→中（5000h，3.09 GB） | — | 中文 `.lrc` |

中文直出：用第二个模型 + `TASK=translate`。它通常**比 1.5B 转录还快**
（8 轨 / 190 分钟音频，双卡 14 分钟），切分更细、行数是逐句翻译的 2–3 倍。
适合「原味直译」或备用，不太适合逐行字幕对齐。

## 批量布局

一个数据集可以放多部作品。Kaggle CLI 默认跳过子目录，所以用扁平、带前缀的布局：

```
ep01__track01.mp3
ep01__track02.mp3
ep02__track01.mp3
mapping.json          # 键也带同样的前缀
```

一次 push 跑完全部，省掉重复下模型的时间，也不用拿几个 kernel 去抢 2 个 GPU 会话名额。

## 排查命令

```bash
# 当前阶段与 GPU 状态
python -m kaggle kernels status user/kernel-slug
python -m kaggle kernels logs user/kernel-slug

# 配额与活跃会话
python -m kaggle quota
```

notebook 会按顺序打印：Python/torch/GPU 信息、pip 返回码、`nvidia lib dirs`、
`libcublas.so.12 available`、仓库版本、解码参数、下载的模型文件、作品/音轨清单、
逐轨进度、最终计数。跑失败时看**第一条** traceback，不要看最后一行。
