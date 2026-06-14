"""音频预处理：用打包好的 ffmpeg 把任意录音转码为 16kHz 单声道 WAV。

转码到 16kHz / 单声道是几乎所有语音识别模型的标准输入格式，既能大幅
压缩大文件体积，又不损失识别所需的信息。ffmpeg 二进制由 imageio-ffmpeg
随包提供，用户无需自行安装。
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import imageio_ffmpeg


def get_ffmpeg_exe() -> str:
    """返回随包携带的 ffmpeg 可执行文件路径。"""
    return imageio_ffmpeg.get_ffmpeg_exe()


def probe_duration(path: str | Path) -> float:
    """返回音频时长（秒）。失败时返回 0.0。"""
    ffmpeg = get_ffmpeg_exe()
    # ffmpeg 没有独立的 ffprobe，这里用 -i 读取 stderr 里的 Duration 信息。
    proc = subprocess.run(
        [ffmpeg, "-i", str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    for line in proc.stderr.splitlines():
        line = line.strip()
        if line.startswith("Duration:"):
            # 形如 "Duration: 00:12:34.56, start: ..."
            stamp = line.split("Duration:")[1].split(",")[0].strip()
            try:
                h, m, s = stamp.split(":")
                return int(h) * 3600 + int(m) * 60 + float(s)
            except ValueError:
                return 0.0
    return 0.0


def transcode_to_wav(
    src: str | Path,
    dst: str | Path,
    sample_rate: int = 16000,
) -> Path:
    """把任意音/视频文件转码为 16kHz 单声道 16-bit PCM WAV。

    返回输出文件路径。若 ffmpeg 失败会抛出 RuntimeError。
    """
    src = Path(src)
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = get_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(src),
        "-vn",  # 丢弃视频轨（支持直接喂视频会议录像）
        "-ac",
        "1",  # 单声道
        "-ar",
        str(sample_rate),  # 采样率
        "-acodec",
        "pcm_s16le",
        str(dst),
    ]
    proc = subprocess.run(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    if proc.returncode != 0 or not dst.exists():
        raise RuntimeError(f"ffmpeg 转码失败：\n{proc.stderr[-2000:]}")
    return dst
