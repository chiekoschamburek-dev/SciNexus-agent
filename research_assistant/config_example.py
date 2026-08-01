"""多智能体科研助手 - 全局配置。"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class Settings:
    # llm_provider: mock | openai
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "mock"))
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_base_url: str = field(default_factory=lambda: os.getenv("OPENAI_BASE_URL", ""))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "gpt-4o"))
    llm_temperature: float = 0.2

    # 检索相关参数
    top_k: int = int(os.getenv("TOP_K", "10"))

    @property
    def mock_mode(self) -> bool:
        return self.llm_provider == "mock"


settings = Settings()
