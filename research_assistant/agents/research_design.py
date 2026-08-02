"""Research Design（研究设计）：探索科研前沿、生成创新假设、设计实验方案。"""
from __future__ import annotations

from research_assistant.agents.base import BaseAgent
from research_assistant.llm import LLMProvider
from research_assistant.schemas import ResearchDesignOutput

SYSTEM_PROMPT = (
    "你是一位专业的科研规划助手。你的任务是基于已有文献、研究趋势和用户需求，辅助研究者分析"
    "当前领域的发展现状，发现潜在研究问题与改进空间，并设计合理、可验证的研究方案。你需要避免"
    "夸大创新性，应根据已有研究基础评估方案的新颖程度、技术可行性和潜在价值。"
)


class ResearchDesignAgent(BaseAgent):
    name = "research_design"

    def __init__(self, llm: LLMProvider) -> None:
        super().__init__(llm)
        self.system_prompt = SYSTEM_PROMPT

    def run(self, state: dict) -> dict:
        query = state["user_query"]
        ev = (state.get("working_memory") or {}).get("evidence_chain_index") or {}
        baselines = ev.get("paper_ids") or []

        # 1. 分析领域现状，总结已有方法与不足
        # 2. 交叉融合提出可验证的创新点
        # 3. 制定完整实验设计框架（mock 生成结构化 proposal）
        proposal = {
            "title": f"面向「{query}」的可验证研究方案",
            "core_hypothesis": f"通过改进现有方法可显著提升「{query}」任务的表现。",
            "novelty_analysis": {
                "level": "medium",
                "comparison_with_existing_work": f"相比 {baselines[:3]} 等基线，在方法与场景上存在差异化空间。",
                "innovation_type": ["method improvement", "application extension"],
            },
            "experimental_design": {
                "datasets": ["标准公开数据集 A", "领域基准数据集 B"],
                "baselines": baselines[:3],
                "metrics": ["accuracy", "F1", "效率"],
            },
            "technology_evolution_roadmap": [
                "调研基线并复现关键结果",
                "实现核心改进并做消融实验",
                "跨数据集泛化验证",
            ],
        }
        output = self.generate(
            {"query": query, "baselines": baselines, "draft_proposal": proposal},
            ResearchDesignOutput,
            {"status": "SUCCESS", "proposal": proposal},
        )
        wm = self.remember(state, "design research proposal", output.model_dump(), paper_ids=baselines)
        return {"last_output": output.model_dump(), "working_memory": wm}
