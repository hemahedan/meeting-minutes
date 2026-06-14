"""配置与默认值。API Key 优先从环境变量读取，也可在 GUI 中临时填写。"""

from __future__ import annotations

import os

# 可选的 Whisper 模型规格（体积/速度/精度权衡）。
WHISPER_MODELS: list[str] = [
    "large-v3",
    "medium",
    "small",
    "base",
    "tiny",
]

# 环境变量名约定。
ENV_KEYS = {
    "deepseek": "DEEPSEEK_API_KEY",
    "qwen": "DASHSCOPE_API_KEY",
}


def get_api_key_from_env(provider: str) -> str:
    return os.environ.get(ENV_KEYS.get(provider, ""), "")
