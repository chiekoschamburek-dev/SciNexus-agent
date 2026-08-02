"""多智能体科研助手 - 全局配置。"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# 从项目根目录加载 .env（若存在），优先级低于已设置的环境变量
load_dotenv(Path(__file__).resolve().parent.parent / ".env")


@dataclass
class Settings:
    # llm_provider: mock | openai | ollama
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "mock"))
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_base_url: str = field(default_factory=lambda: os.getenv("OPENAI_BASE_URL", ""))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "gpt-4o"))
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.2"))

    # Ollama 本地模型
    ollama_base_url: str = field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    ollama_model: str = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "qwen2.5:7b"))

    # 检索相关参数
    top_k: int = int(os.getenv("TOP_K", "10"))

    @property
    def mock_mode(self) -> bool:
        return self.llm_provider == "mock"


settings = Settings()
