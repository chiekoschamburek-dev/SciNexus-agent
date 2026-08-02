"""LLM 接入层：mock（默认，无外部依赖）/ openai（兼容端点）/ ollama（本地模型）。

所有 provider 都要求结构化输出：
- mock:     返回各 agent 预置的占位数据
- openai:   通过 openai SDK 的 response_format=json_schema 严格结构化输出
- ollama:   通过原生 /api/chat 接口，format 传入 JSON Schema 引导解码（qwen2.5 等本地模型）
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
    """Mock：返回 user_payload["_mock_data"]，保证完全符合 schema。"""

    def complete(self, system_prompt: str, user_payload: dict, output_model: type[BaseModel]) -> BaseModel:
        data = user_payload.get("_mock_data") or {}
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


class OllamaProvider(LLMProvider):
    """本地 Ollama 接入：原生 /api/chat，format 传 JSON Schema 做引导解码。

    qwen2.5:7b 在 Ollama 上支持 JSON Schema 约束生成；若该模型不支持严格 schema，
    自动降级为 format="json"（任意合法 JSON）后再由模型解析，最后仍用 pydantic 校验。
    """

    def __init__(self, base_url: str | None = None, model: str | None = None) -> None:
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.model = model or settings.ollama_model

    def complete(self, system_prompt: str, user_payload: dict, output_model: type[BaseModel]) -> BaseModel:
        import urllib.request
        import urllib.error

        schema = output_model.model_json_schema()
        payload = {k: v for k, v in user_payload.items() if not k.startswith("_")}
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": settings.llm_temperature},
        }
        last_error: Exception | None = None
        for fmt in (schema, "json"):
            body["format"] = fmt
            try:
                req = urllib.request.Request(
                    f"{self.base_url}/api/chat",
                    data=json.dumps(body).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=120) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                text = raw["message"]["content"]
                return output_model.model_validate_json(_strip_fences(text))
            except urllib.error.URLError as e:
                # 传输层错误（如服务未启动）不降级重试，直接抛出以便定位
                raise ConnectionError(f"无法连接 Ollama ({self.base_url}): {e}") from e
            except Exception as e:  # JSON 解析或 schema 校验失败 -> 降级重试
                last_error = e
        raise RuntimeError(f"Ollama 结构化输出校验失败({self.model}): {last_error}")


def _strip_fences(text: str) -> str:
    """去掉模型可能输出的 markdown 代码块围栏。"""
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        lines = [ln for ln in lines if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    return text


def get_llm() -> LLMProvider:
    if settings.mock_mode:
        return MockProvider()
    if settings.llm_provider == "ollama":
        return OllamaProvider()
    return OpenAIChatProvider()
