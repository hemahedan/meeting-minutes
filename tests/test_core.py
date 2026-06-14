"""不依赖模型/网络的核心逻辑测试。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_minutes import asr, export, summarize  # noqa: E402


def test_segments_to_text_with_and_without_timestamps():
    segs = [
        asr.TranscriptSegment(start=0.0, end=3661.5, text=" 大家好"),
        asr.TranscriptSegment(start=3661.5, end=3665.0, text="开始开会"),
    ]
    plain = asr.segments_to_text(segs, with_timestamps=False)
    assert plain == "大家好\n开始开会"

    stamped = asr.segments_to_text(segs, with_timestamps=True)
    assert "[00:00:00 - 01:01:01]" in stamped
    assert "大家好" in stamped


def test_split_text_short_returns_single_chunk():
    chunks = summarize._split_text("一段很短的文本", max_chars=100)
    assert chunks == ["一段很短的文本"]


def test_split_text_long_splits_into_multiple_chunks():
    text = "\n".join(f"第{i}段内容" for i in range(100))
    chunks = summarize._split_text(text, max_chars=50)
    assert len(chunks) > 1
    # 拼回去内容不丢失
    assert "第0段内容" in chunks[0]
    assert "第99段内容" in chunks[-1]


def test_llm_config_resolves_defaults():
    cfg = summarize.LLMConfig(provider="deepseek", api_key="x")
    assert cfg.resolved_base_url() == "https://api.deepseek.com"
    assert cfg.resolved_model() == "deepseek-chat"

    cfg2 = summarize.LLMConfig(provider="qwen", api_key="x", model="qwen-max")
    assert "dashscope" in cfg2.resolved_base_url()
    assert cfg2.resolved_model() == "qwen-max"


def test_export_docx_returns_nonempty_bytes():
    data = export.text_to_docx_bytes("会议纪要", "# 标题\n- 要点一\n正文段落")
    assert isinstance(data, bytes)
    assert len(data) > 0
    # docx 实为 zip，文件头为 PK
    assert data[:2] == b"PK"
