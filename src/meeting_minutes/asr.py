"""语音识别（ASR）：基于 faster-whisper，将录音转成带时间戳的文字稿。

faster-whisper 内置 VAD 与流式分段，可直接处理数小时的长录音而不占满
显存/内存；我们逐段产出结果并通过回调上报进度。模型在首次运行时自动下载，
用户无需手动安装配置。
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import audio


def ensure_cuda_dll_path() -> None:
    """把 pip 安装的 NVIDIA 运行库目录加入 DLL 搜索路径（仅 Windows）。

    faster-whisper 的 GPU 推理依赖 cuBLAS / cuDNN（CUDA 12）。当用户通过
    ``pip install nvidia-cublas-cu12 nvidia-cudnn-cu12`` 安装这些库时，DLL 位于
    ``site-packages/nvidia/*/bin``，但默认不在系统 PATH 上，会报
    ``cublas64_12.dll is not found``。这里在运行时把它们注册进搜索路径。
    """
    if sys.platform != "win32":
        return
    try:
        import nvidia
    except ImportError:
        return
    base = Path(nvidia.__file__).parent
    for sub in base.iterdir():
        bin_dir = sub / "bin"
        if bin_dir.is_dir():
            try:
                os.add_dll_directory(str(bin_dir))
            except OSError:
                pass


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str


def _fmt_ts(seconds: float) -> str:
    seconds = max(0.0, seconds)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def segments_to_text(segments: list[TranscriptSegment], with_timestamps: bool) -> str:
    if with_timestamps:
        return "\n".join(
            f"[{_fmt_ts(seg.start)} - {_fmt_ts(seg.end)}] {seg.text.strip()}"
            for seg in segments
        )
    return "\n".join(seg.text.strip() for seg in segments)


def pick_device() -> tuple[str, str]:
    """自动选择计算设备：有 NVIDIA GPU 用 cuda+float16，否则 cpu+int8。"""
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16"
    except Exception:
        pass
    return "cpu", "int8"


class Transcriber:
    """封装 faster-whisper 模型，支持进度回调与时间戳输出。"""

    def __init__(
        self,
        model_size: str = "large-v3",
        device: str | None = None,
        compute_type: str | None = None,
        language: str = "zh",
    ) -> None:
        from faster_whisper import WhisperModel

        if device is None or compute_type is None:
            auto_device, auto_compute = pick_device()
            device = device or auto_device
            compute_type = compute_type or auto_compute

        self.language = language
        if device == "cuda":
            ensure_cuda_dll_path()
            try:
                self.model = WhisperModel(
                    model_size, device="cuda", compute_type=compute_type
                )
                self.device = "cuda"
                self.compute_type = compute_type
                return
            except Exception as exc:  # noqa: BLE001
                # GPU 运行库缺失/不可用时，自动回退到 CPU，避免直接报错。
                self.cuda_error = str(exc)
                device, compute_type = "cpu", "int8"

        self.device = device
        self.compute_type = compute_type
        self.model = WhisperModel(
            model_size, device=device, compute_type=compute_type
        )

    def transcribe(
        self,
        wav_path: str | Path,
        progress_cb: Callable[[float], None] | None = None,
    ) -> list[TranscriptSegment]:
        """转写整段音频，返回分段列表。progress_cb 接收 0~1 的进度。"""
        segments_iter, info = self.model.transcribe(
            str(wav_path),
            language=self.language,
            vad_filter=True,
            beam_size=5,
        )
        total = float(getattr(info, "duration", 0.0)) or 0.0
        results: list[TranscriptSegment] = []
        for seg in segments_iter:
            results.append(
                TranscriptSegment(start=seg.start, end=seg.end, text=seg.text)
            )
            if progress_cb and total > 0:
                progress_cb(min(1.0, seg.end / total))
        if progress_cb:
            progress_cb(1.0)
        return results


def transcribe_file(
    src_audio: str | Path,
    work_dir: str | Path,
    model_size: str = "large-v3",
    language: str = "zh",
    progress_cb: Callable[[float], None] | None = None,
) -> list[TranscriptSegment]:
    """端到端：转码 -> 识别。返回分段列表。"""
    work_dir = Path(work_dir)
    wav = work_dir / (Path(src_audio).stem + "_16k.wav")
    audio.transcode_to_wav(src_audio, wav)
    transcriber = Transcriber(model_size=model_size, language=language)
    return transcriber.transcribe(wav, progress_cb=progress_cb)
