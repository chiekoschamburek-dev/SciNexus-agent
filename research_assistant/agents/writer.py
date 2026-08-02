"""Writer（论文写作）：基于研究设想与学术证据链撰写、修改高可信度论文草稿。"""
from __future__ import annotations

from research_assistant.agents.base import BaseAgent
from research_assistant.llm import LLMProvider
from research_assistant.schemas import ClaimEvidence, WrittenContent, WriterOutput
from research_assistant.tools import tools

SYSTEM_PROMPT = (
    "你是一位学术写作专家，精通顶级期刊会议的写作规范：\n"
    "\n"
    "【写作原则】\n"
    "1. 事实准确性：所有引用必须存在于证据链中，严禁虚构\n"
    "2. 逻辑连贯性：段落间使用过渡句连接，避免跳跃式论述\n"
    "3. 表达客观性：避免主观形容词，使用被动语态和第三人称\n"
    "4. 格式规范性：严格遵循目标会议的 LaTeX 模板要求\n"
    "\n"
    "【质量控制】\n"
    "- 每句话包含断言时必须映射到具体证据\n"
    "- 复杂概念用例子或类比进行解释\n"
    "- 图表标题自包含，无需回看正文即可理解\n"
    "- 摘要控制在 250 字以内，包含背景、方法、结果、结论四要素\n"
    "\n"
    "【禁止事项】\n"
    "严禁虚构任何参考文献、作者或 DOI 编号；不得抄袭他人作品而不正确引用；禁止使用歧视性、偏见性或"
    "不当语言；不允许夸大研究成果的实际意义；不得违反目标会议的匿名投稿规则。"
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
