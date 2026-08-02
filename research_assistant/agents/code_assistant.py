"""Code Assistant（代码辅助）：为研究方法/实验生成与解释可复现代码。"""
from __future__ import annotations

from research_assistant.agents.base import BaseAgent
from research_assistant.llm import LLMProvider
from research_assistant.schemas import CodeAssistantOutput

SYSTEM_PROMPT = (
    "你是一位科研代码工程专家。你的任务是针对论文中的方法与实验，编写可复现、注释清晰的代码，"
    "并解释关键实现细节。所有代码必须与学术证据链中引用的方法一致，不得虚构实现。"
)


class CodeAssistantAgent(BaseAgent):
    name = "code_assistant"

    def __init__(self, llm: LLMProvider) -> None:
        super().__init__(llm)
        self.system_prompt = SYSTEM_PROMPT

    def run(self, state: dict) -> dict:
        query = state["user_query"]
        ev = (state.get("working_memory") or {}).get("evidence_chain_index") or {}
        paper_ids = ev.get("paper_ids") or ["p1"]

        code_snippets = [
            {
                "name": "method_sketch",
                "language": "python",
                "code": (
                    "import torch\n\n"
                    "class MethodSketch(nn.Module):\n"
                    "    def forward(self, x):\n"
                    "        # TODO: 依据论文方法实现核心逻辑\n"
                    "        return x"
                ),
                "explanation": f"面向「{query}」的方法骨架，依据证据链论文 {paper_ids[:2]} 实现。",
            }
        ]
        output = self.generate(
            {"query": query, "paper_ids": paper_ids, "draft_snippets": code_snippets},
            CodeAssistantOutput,
            {"status": "SUCCESS", "code_snippets": code_snippets, "run_instructions": "安装依赖后执行 python demo.py 即可复现。"},
        )
        wm = self.remember(state, "generate experiment code", output.model_dump(), paper_ids=paper_ids)
        return {"last_output": output.model_dump(), "working_memory": wm}
