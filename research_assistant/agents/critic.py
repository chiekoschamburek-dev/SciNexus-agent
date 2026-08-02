"""Critic（论文审查与决策）：模拟顶会审稿人，事实核查 + 格式审计 + 投稿匹配决策。"""
from __future__ import annotations

from research_assistant.agents.base import BaseAgent
from research_assistant.llm import LLMProvider
from research_assistant.schemas import (
    CriticOutput,
    Issue,
    ReviewReport,
    VenueMatch,
    VenueMatchingAnalysis,
)
from research_assistant.tools import tools

SYSTEM_PROMPT = (
    "你是一位严苛的顶会 Senior Area Chair 审稿人。你需要从 1事实真实性（检测虚假引用与伪造数据）、"
    "2逻辑完备性（Soundness）、3格式与合规性（页数/匿名规则）三个维度进行严格审查。对于不合规或"
    "存在幻觉的内容，必须给出具体的修改指引（Action Required）。"
)


class CriticAgent(BaseAgent):
    name = "critic"

    def __init__(self, llm: LLMProvider) -> None:
        super().__init__(llm)
        self.system_prompt = SYSTEM_PROMPT

    def run(self, state: dict) -> dict:
        query = state["user_query"]
        wm = state.get("working_memory") or {}
        ev = wm.get("evidence_chain_index") or {}
        paper_ids = ev.get("paper_ids") or []
        last_output = state.get("last_output") or {}
        latex = (last_output.get("written_content") or {}).get("latex_payload", "")

        # 1. 逐一比对草稿引用 Tag 与双图谱数据库，核查幻觉
        writer_cited = [c["cited_paper_ids"] for c in ([last_output.get("written_content")] if last_output else [])]
        cited_ids = writer_cited[0] if writer_cited and writer_cited[0] else []
        fake_citations = [c for c in cited_ids if c not in paper_ids]
        issues = []
        if fake_citations:
            issues.append(
                Issue(
                    type="Fake Citation",
                    location="Reference Section",
                    detail=f"以下引用不在证据链中: {fake_citations}",
                    action_required="删除或替换为证据链内文献",
                )
            )

        # 2. 调用 Format Skill 核对目标会议格式要求
        venue_hits = tools.call("venue_db", query=query)
        recommended = [
            VenueMatch(name=v["venue"], score=int(v["acceptance"] * 90))
            for v in venue_hits[:3]
        ]

        # 3. 生成多维评分矩阵与复盘指引，输出最优投稿策略
        decision = "ACCEPT" if not issues else "REJECT_WITH_REVISION"
        report = ReviewReport(
            decision=decision,
            overall_score=7.5 if not issues else 5.0,
            sub_scores={"soundness": 8, "novelty": 7, "presentation": 7},
            issues_found=issues,
            venue_matching_analysis=VenueMatchingAnalysis(
                recommended_venues=recommended,
                match_reason=f"依据 {query} 方向与会议接收率计算的匹配度。",
            ),
        )
        output = self.generate(
            {
                "query": query,
                "paper_latex": latex,
                "evidence_chain": paper_ids,
                "candidate_venues": [v.model_dump() for v in recommended],
                "draft_report": report.model_dump(),
            },
            CriticOutput,
            {"status": "SUCCESS", "review_report": report.model_dump()},
        )
        wm = self.remember(state, "review paper & match venue", output.model_dump(), paper_ids=paper_ids)
        return {"last_output": output.model_dump(), "working_memory": wm}
