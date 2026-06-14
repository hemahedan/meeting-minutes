"""会议纪要生成：把文字稿交给大模型（DeepSeek / 通义千问）总结成会议纪要。

两家服务都提供 OpenAI 兼容接口，因此统一用 openai SDK 调用，只切换
base_url 与模型名。文字稿很长时采用 map-reduce：先分块各自总结，再把
各块小结汇总成最终纪要，避免超出上下文长度。
"""

from __future__ import annotations

from dataclasses import dataclass

from openai import OpenAI

# 各服务商的 OpenAI 兼容端点与默认模型。
PROVIDERS: dict[str, dict[str, str]] = {
    "deepseek": {
        "label": "DeepSeek",
        "base_url": "https://api.deepseek.com",
        "default_model": "deepseek-chat",
    },
    "qwen": {
        "label": "通义千问 (Qwen)",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "default_model": "qwen-plus",
    },
}

SYSTEM_PROMPT = (
    "你是一名专业的会议秘书。请根据提供的会议文字记录，整理出条理清晰、"
    "准确客观的中文会议纪要。不要编造文字记录中不存在的信息。"
)

MINUTES_PROMPT = """请根据以下会议文字记录，生成结构化的会议纪要，使用 Markdown 格式，包含以下部分：

# 会议纪要

## 一、会议主题
（用一句话概括本次会议的主题）

## 二、内容摘要
（分点概述会议讨论的主要内容）

## 三、关键决议
（列出会议达成的决定、结论；若无则写"无"）

## 四、待办事项
（以表格列出：事项 | 负责人 | 截止时间。无法确定的填"待定"；若无则写"无"）

## 五、其他事项
（其他需要记录的信息；若无可省略）

会议文字记录如下：
---
{transcript}
---
"""

CHUNK_PROMPT = """以下是一段较长会议记录的其中一部分（第 {idx}/{total} 段）。
请客观、简洁地总结这一段的主要内容、讨论要点、提到的决议和待办，保留关键细节。

记录片段：
---
{chunk}
---
"""

REDUCE_PROMPT = """以下是同一场会议按时间顺序拆分后、各段的小结。
请将它们整合成一份完整、连贯、不重复的会议纪要。

各段小结：
---
{summaries}
---
"""


@dataclass
class LLMConfig:
    provider: str
    api_key: str
    model: str | None = None
    base_url: str | None = None
    temperature: float = 0.3

    def resolved_base_url(self) -> str:
        if self.base_url:
            return self.base_url
        return PROVIDERS[self.provider]["base_url"]

    def resolved_model(self) -> str:
        if self.model:
            return self.model
        return PROVIDERS[self.provider]["default_model"]


def _client(cfg: LLMConfig) -> OpenAI:
    return OpenAI(api_key=cfg.api_key, base_url=cfg.resolved_base_url())


def _chat(cfg: LLMConfig, client: OpenAI, user_prompt: str) -> str:
    resp = client.chat.completions.create(
        model=cfg.resolved_model(),
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=cfg.temperature,
    )
    return resp.choices[0].message.content or ""


def _split_text(text: str, max_chars: int) -> list[str]:
    """按段落把长文本切分成不超过 max_chars 的块。"""
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    current = ""
    for para in text.split("\n"):
        if len(current) + len(para) + 1 > max_chars and current:
            chunks.append(current)
            current = ""
        current += para + "\n"
    if current.strip():
        chunks.append(current)
    return chunks


def generate_minutes(
    transcript: str,
    cfg: LLMConfig,
    max_chars_per_chunk: int = 12000,
    progress_cb=None,
) -> str:
    """根据文字稿生成会议纪要。文本过长时自动 map-reduce。"""
    client = _client(cfg)
    chunks = _split_text(transcript, max_chars_per_chunk)

    if len(chunks) == 1:
        if progress_cb:
            progress_cb(0.1)
        result = _chat(cfg, client, MINUTES_PROMPT.format(transcript=transcript))
        if progress_cb:
            progress_cb(1.0)
        return result

    # map 阶段：逐段总结
    partial: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        summary = _chat(
            cfg,
            client,
            CHUNK_PROMPT.format(idx=i, total=len(chunks), chunk=chunk),
        )
        partial.append(f"【第{i}段小结】\n{summary}")
        if progress_cb:
            progress_cb(0.8 * i / len(chunks))

    # reduce 阶段：汇总
    combined = "\n\n".join(partial)
    final = _chat(cfg, client, REDUCE_PROMPT.format(summaries=combined))
    final = _chat(cfg, client, MINUTES_PROMPT.format(transcript=final))
    if progress_cb:
        progress_cb(1.0)
    return final
