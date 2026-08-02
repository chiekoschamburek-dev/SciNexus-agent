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
    # OpenAI 兼容端点的 JSON 输出模式: schema | json_object | auto | none
    #   schema       = OpenAI Structured Outputs（response_format=json_schema）
    #   json_object  = 老式 JSON 模式（DeepSeek 等端点不支持 json_schema，需用此项）
    #   auto         = 按 base_url 含 "deepseek" 自动切换（默认）
    #   none         = 不传 response_format，仅靠 prompt 要求 JSON
    openai_json_mode: str = field(default_factory=lambda: os.getenv("OPENAI_JSON_MODE", "auto"))
    supervisor_openai_json_mode: str = field(
        default_factory=lambda: os.getenv("SUPERVISOR_OPENAI_JSON_MODE", os.getenv("OPENAI_JSON_MODE", "auto"))
    )

    # Supervisor 是控制平面，可配置为比业务 agent 更强的独立模型。未设置时继承通用 LLM 配置。
    supervisor_llm_provider: str = field(default_factory=lambda: os.getenv("SUPERVISOR_LLM_PROVIDER", os.getenv("LLM_PROVIDER", "mock")))
    supervisor_openai_api_key: str = field(default_factory=lambda: os.getenv("SUPERVISOR_OPENAI_API_KEY", os.getenv("OPENAI_API_KEY", "")))
    supervisor_openai_base_url: str = field(default_factory=lambda: os.getenv("SUPERVISOR_OPENAI_BASE_URL", os.getenv("OPENAI_BASE_URL", "")))
    supervisor_llm_model: str = field(default_factory=lambda: os.getenv("SUPERVISOR_LLM_MODEL", os.getenv("LLM_MODEL", "gpt-4o")))
    supervisor_llm_temperature: float = float(os.getenv("SUPERVISOR_LLM_TEMPERATURE", os.getenv("LLM_TEMPERATURE", "0.2")))

    # Ollama 本地模型
    ollama_base_url: str = field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    ollama_model: str = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "qwen2.5:7b"))
    supervisor_ollama_base_url: str = field(default_factory=lambda: os.getenv("SUPERVISOR_OLLAMA_BASE_URL", os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")))
    supervisor_ollama_model: str = field(default_factory=lambda: os.getenv("SUPERVISOR_OLLAMA_MODEL", os.getenv("OLLAMA_MODEL", "qwen2.5:7b")))

    # 检索相关参数
    top_k: int = int(os.getenv("TOP_K", "10"))

    @property
    def mock_mode(self) -> bool:
        return self.llm_provider == "mock"


settings = Settings()
