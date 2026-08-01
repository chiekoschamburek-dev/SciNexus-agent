"""LLM 接入层：先以 mock 模式跑通整条工作流，预留 OpenAI 兼容接入。

llm_provider=mock 时不依赖任何外部服务，返回符合 schema 的占位数据；
llm_provider=openai 时通过 openai SDK（兼容 DeepSeek/通义等端点）走结构化输出。
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod

from pydantic import BaseModel

from research_assistant.config import settings


class LLMProvider(ABC):
    @abstractmethod
    def complete(self, system_prompt: str, user_payload: dict, output_model: type[BaseModel]) -> BaseModel:
        """以结构化方式让模型按 output_model 输出。"""

    @property
    def name(self) -> str:
        return self.__class__.__name__


class MockProvider(LLMProvider):
    """Mock：由各 agent 传入预置数据，保证返回完全符合 schema。"""

    def __init__(self) -> None:
        self._mock_responses: dict[str, dict] = {}

    def register(self, key: str, data: dict) -> None:
        self._mock_responses[key] = data

    def complete(self, system_prompt: str, user_payload: dict, output_model: type[BaseModel]) -> BaseModel:
        key = user_payload.get("_mock_key") or user_payload.get("agent")
        data = self._mock_responses.get(key, {})
        # 由各 agent 注入；若未注册则回退到空 schema 实例
        return output_model(**data)


class OpenAIChatProvider(LLMProvider):
    """OpenAI 兼容接入：使用 response_format=json_schema 保证结构化输出。"""

    def __init__(self) -> None:
        from openai import OpenAI

        self._client = OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url or None)

    def complete(self, system_prompt: str, user_payload: dict, output_model: type[BaseModel]) -> BaseModel:
        schema = output_model.model_json_schema()
        payload = {k: v for k, v in user_payload.items() if not k.startswith("_")}
        resp = self._client.chat.completions.create(
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            response_format={"type": "json_schema", "json_schema": {"name": output_model.__name__, "schema": schema}},
        )
        text = resp.choices[0].message.content
        return output_model.model_validate_json(text)


def get_llm() -> LLMProvider:
    if settings.mock_mode:
        return MockProvider()
    return OpenAIChatProvider()
