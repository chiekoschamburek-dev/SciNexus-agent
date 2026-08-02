"""Writer（论文写作）：基于研究设想与学术证据链撰写、修改高可信度论文草稿。"""
from __future__ import annotations

from research_assistant.agents.base import BaseAgent
from research_assistant.llm import LLMProvider
from research_assistant.schemas import ClaimEvidence, WrittenContent, WriterOutput
from research_assistant.tools import tools

SYSTEM_PROMPT = (
    "你是一位学术论文撰写专家。你的语言必须严谨、客观，符合顶级学术期刊的表达风格。绝对红线："
    "你引用的每一篇文献必须存在于学术证据链中，绝对不允许虚构作者或 DOI。每一句包含断言的表述"
    "必须映射到具体证据，并通过 DPO 风格进行微调对齐。"
)


class WriterAgent(BaseAgent):
    name = "writer"

    def __init__(self, llm: LLMProvider) -> None:
        super().__init__(llm)
        self.system_prompt = SYSTEM_PROMPT

    def run(self, state: dict) -> dict:
        query = state["user_query"]
        wm = state.get("working_memory") or {}
        ev = wm.get("evidence_chain_index") or {}
        paper_ids = ev.get("paper_ids") or []

        # 1. 从全局工作记忆中提取证据链 Chunk
        chunks = []
        for pid in paper_ids[:3]:
            chunks.extend(tools.call("pdf_parser", paper_id=pid).get("chunks", []))
        anchors = [c["chunk_id"] for c in chunks[:3]]

        # 2. 生成包含真实引用的 LaTeX 文本，建立「断言-证据」映射表
        cited = paper_ids[:3]
        latex = (
            "\\section{Abstract}\n"
            f"我们针对 {query} 展开研究，相关工作建立在已有成果之上"
            + "".join(f"~\\cite{{{pid}}}" for pid in cited)
            + "。\n"
        )
        claim_map = [
            ClaimEvidence(claim=f"已有工作 {pid} 为本文提供基础。", source_chunk_id=anchors[i] if i < len(anchors) else "")
            for i, pid in enumerate(cited)
        ]

        # 3. 通过 DPO 风格对齐，去除口语化表述（mock 直接对齐文本）
        latex = tools.call("dpo_align", text=latex, style="IEEE")

        content = WrittenContent(
            section_name="Abstract",
            latex_payload=latex,
            cited_paper_ids=cited,
            claim_evidence_map=claim_map,
        )
        output = self.generate(
            {"query": query, "paper_ids": paper_ids, "evidence_anchors": anchors, "draft_content": content.model_dump()},
            WriterOutput,
            {"status": "SUCCESS", "written_content": content.model_dump()},
        )
        wm = self.remember(state, "write paper draft", output.model_dump(), paper_ids=cited)
        return {"last_output": output.model_dump(), "working_memory": wm}
