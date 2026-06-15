# 🎙️ 会议录音转文字 / 会议纪要生成

一个带网页界面的工具：上传会议录音 → 自动语音识别成**文字稿** →（可选）用大模型总结成**会议纪要**，并支持导出 `.txt` / `.md` / `.docx`。

## 功能特点

- **处理大文件**：用打包的 ffmpeg 把录音转码为 16kHz 单声道，大幅压缩体积；`faster-whisper` 内置 VAD + 流式分段，几个小时的长录音也不会爆内存/显存。
- **中文语音识别**：基于 `faster-whisper`（Whisper large-v3），自动检测 NVIDIA GPU 加速（无 GPU 时回退 CPU）。模型首次运行**自动下载**，无需手动安装配置。
- **会议纪要生成**：界面可选 **DeepSeek** 或 **通义千问 (Qwen)**；文字稿过长时自动 map-reduce 分段总结再汇总。
- **两种模式**：可只做"录音转文字"，也可勾选"转文字后生成会议纪要"。
- **网页 GUI**：基于 Streamlit，支持上传、选择模型、查看进度、在线预览与下载。

## 环境要求

- Python 3.10+
- （推荐）NVIDIA GPU + 已安装 CUDA 驱动，可显著加速识别；无 GPU 也能用 CPU 运行。
- 无需单独安装 ffmpeg（由 `imageio-ffmpeg` 提供）。

## 安装

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

> 在有 NVIDIA GPU 的机器上，`faster-whisper` 会自动使用 GPU。若 GPU 不可用，会自动回退到 CPU（`int8`）。

## 运行

```bash
streamlit run app.py
```

浏览器打开终端里显示的地址（默认 http://localhost:8501）。

## 使用步骤

1. 侧边栏选择 Whisper 模型（默认 `large-v3`，弱机可选 `medium`/`small`）与识别语言（默认中文）。
2. 如需生成纪要，勾选「转文字后生成会议纪要」，选择服务商并填写 API Key。
3. 上传会议录音/录像，点击「开始处理」。
4. 查看文字稿与会议纪要，按需下载。

### API Key 配置

可在界面临时填写，也可用环境变量预设，避免每次输入：

| 服务商 | 环境变量 |
| --- | --- |
| DeepSeek | `DEEPSEEK_API_KEY` |
| 通义千问 (Qwen) | `DASHSCOPE_API_KEY` |

## 项目结构

```
meeting-minutes/
├── app.py                       # Streamlit 入口
├── requirements.txt
├── src/meeting_minutes/
│   ├── audio.py                 # ffmpeg 转码 / 时长探测
│   ├── asr.py                   # faster-whisper 语音识别
│   ├── summarize.py             # DeepSeek / Qwen 生成纪要（map-reduce）
│   ├── export.py                # 导出 .docx
│   └── config.py                # 模型/环境变量配置
└── README.md
```

## 常见问题

- **首次运行很慢？** 第一次会下载 Whisper 模型（large-v3 约 3GB），之后会缓存。
- **没有 GPU 可以用吗？** 可以，会自动用 CPU；建议用较小模型（如 `small`）以提升速度。
- **报错 `cublas64_12.dll is not found`？** 这是缺少 GPU 的 CUDA 运行库。安装本项目的依赖（`requirements.txt` 已包含 `nvidia-cublas-cu12`、`nvidia-cudnn-cu12`）即可，程序会在启动时自动把这些库加入 DLL 搜索路径；若仍缺失会自动回退到 CPU 运行。也可单独执行：`pip install nvidia-cublas-cu12 nvidia-cudnn-cu12`。
- **想要更好的中文识别？** 可后续接入阿里 FunASR/Paraformer 作为可选 ASR 引擎（接口已预留在 `asr.py` 中）。
