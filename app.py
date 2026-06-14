"""会议录音转文字 / 会议纪要生成 —— Streamlit 网页界面。

运行：
    streamlit run app.py
"""

from __future__ import annotations

import sys
import tempfile
from datetime import datetime
from pathlib import Path

import streamlit as st

# 让脚本无需安装包即可导入 src 下的模块。
sys.path.insert(0, str(Path(__file__).parent / "src"))

from meeting_minutes import asr, config, export, summarize  # noqa: E402

st.set_page_config(page_title="会议录音转纪要", page_icon="🎙️", layout="wide")

st.title("🎙️ 会议录音转文字 / 会议纪要生成")
st.caption(
    "上传会议录音 → 自动语音识别成文字稿 →（可选）用大模型总结成会议纪要。"
)

# ----------------------------- 侧边栏：参数 -----------------------------
with st.sidebar:
    st.header("⚙️ 设置")

    st.subheader("语音识别 (ASR)")
    model_size = st.selectbox(
        "Whisper 模型",
        config.WHISPER_MODELS,
        index=0,
        help="large-v3 精度最高（推荐有 GPU 时使用）；机器较弱可选 medium/small。",
    )
    language = st.selectbox("识别语言", ["zh", "auto", "en"], index=0)
    with_timestamps = st.checkbox("文字稿包含时间戳", value=True)

    st.divider()
    st.subheader("会议纪要 (LLM)")
    gen_minutes = st.checkbox("转文字后生成会议纪要", value=True)

    provider_label_to_key = {v["label"]: k for k, v in summarize.PROVIDERS.items()}
    provider_label = st.selectbox(
        "大模型服务商", list(provider_label_to_key.keys()), disabled=not gen_minutes
    )
    provider = provider_label_to_key[provider_label]

    default_key = config.get_api_key_from_env(provider)
    api_key = st.text_input(
        f"{provider_label} API Key",
        value=default_key,
        type="password",
        disabled=not gen_minutes,
        help="也可通过环境变量预先配置，避免每次填写。",
    )
    model_name = st.text_input(
        "模型名称（留空用默认）",
        value="",
        placeholder=summarize.PROVIDERS[provider]["default_model"],
        disabled=not gen_minutes,
    )

# ----------------------------- 主区：上传与运行 -----------------------------
uploaded = st.file_uploader(
    "上传会议录音 / 录像",
    type=["mp3", "wav", "m4a", "aac", "flac", "ogg", "mp4", "mov", "mkv"],
    accept_multiple_files=False,
)

run = st.button("🚀 开始处理", type="primary", disabled=uploaded is None)

if run and uploaded is not None:
    if gen_minutes and not api_key.strip():
        st.error("已勾选生成会议纪要，请先填写所选服务商的 API Key。")
        st.stop()

    work_dir = Path(tempfile.mkdtemp(prefix="meeting_"))
    src_path = work_dir / uploaded.name
    src_path.write_bytes(uploaded.getbuffer())

    # 1) 语音识别
    st.subheader("① 语音识别")
    asr_bar = st.progress(0.0, text="正在转码并识别音频…")

    def _asr_progress(p: float) -> None:
        asr_bar.progress(min(1.0, p), text=f"语音识别中… {int(p * 100)}%")

    try:
        segments = asr.transcribe_file(
            src_path,
            work_dir,
            model_size=model_size,
            language="zh" if language == "zh" else (None if language == "auto" else language),  # type: ignore[arg-type]
            progress_cb=_asr_progress,
        )
    except Exception as exc:  # noqa: BLE001
        st.error(f"语音识别失败：{exc}")
        st.stop()

    transcript = asr.segments_to_text(segments, with_timestamps=with_timestamps)
    asr_bar.progress(1.0, text="语音识别完成 ✅")

    st.markdown("**文字稿**")
    st.text_area("transcript", transcript, height=300, label_visibility="collapsed")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    st.download_button(
        "⬇️ 下载文字稿 (.txt)",
        transcript.encode("utf-8"),
        file_name=f"transcript_{stamp}.txt",
        mime="text/plain",
    )
    st.download_button(
        "⬇️ 下载文字稿 (.docx)",
        export.text_to_docx_bytes("会议文字记录", transcript),
        file_name=f"transcript_{stamp}.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )

    # 2) 生成会议纪要（可选）
    if gen_minutes:
        st.subheader("② 会议纪要")
        llm_bar = st.progress(0.0, text="正在生成会议纪要…")

        def _llm_progress(p: float) -> None:
            llm_bar.progress(min(1.0, p), text=f"生成纪要中… {int(p * 100)}%")

        cfg = summarize.LLMConfig(
            provider=provider,
            api_key=api_key.strip(),
            model=model_name.strip() or None,
        )
        try:
            # 总结基于纯文字内容，去掉时间戳前缀更干净。
            plain_transcript = asr.segments_to_text(segments, with_timestamps=False)
            minutes = summarize.generate_minutes(
                plain_transcript, cfg, progress_cb=_llm_progress
            )
        except Exception as exc:  # noqa: BLE001
            st.error(f"生成会议纪要失败：{exc}")
            st.stop()

        llm_bar.progress(1.0, text="会议纪要生成完成 ✅")
        st.markdown(minutes)
        st.download_button(
            "⬇️ 下载会议纪要 (.md)",
            minutes.encode("utf-8"),
            file_name=f"minutes_{stamp}.md",
            mime="text/markdown",
        )
        st.download_button(
            "⬇️ 下载会议纪要 (.docx)",
            export.text_to_docx_bytes("会议纪要", minutes),
            file_name=f"minutes_{stamp}.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )

    st.success("处理完成！")
