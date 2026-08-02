"""Knowledge Synthesis（知识综合）：深度阅读与结构化解析单篇或多篇论文。"""
from __future__ import annotations

from research_assistant.agents.base import BaseAgent
from research_assistant.llm import LLMProvider
from research_assistant.schemas import AnchoredText, StructuredElements, SynthesisOutput
from research_assistant.tools import tools

SYSTEM_PROMPT = (
    "你是一位资深同行评审专家与学术译者。你在读取论文 PDF 提取知识时，必须严格按照指定 Schema "
    "提取要素。提取核心创新、实验结果和难点时，必须保留原文段落的精确引用文本与 Chunk ID，"
    "以便于高亮溯源。解释公式时，需将其拆解为【变量含义】与【物理/数学直觉】。"
)


class SynthesisAgent(BaseAgent):
    name = "synthesis"

    def __init__(self, llm: LLMProvider) -> None:
        super().__init__(llm)
        self.system_prompt = SYSTEM_PROMPT

    def run(self, state: dict) -> dict:
        query = state["user_query"]
        ev = (state.get("working_memory") or {}).get("evidence_chain_index") or {}
        paper_ids = ev.get("paper_ids") or ["p1"]

        # 1. 通过 PDF.js 解析器加载全文并定位关键 Chunk 坐标
        chunks = []
        for pid in paper_ids:
            parsed = tools.call("pdf_parser", paper_id=pid)
            chunks.extend(parsed.get("chunks", []))
        target_chunks = [c["chunk_id"] for c in chunks[:6]]

        # 2. 并行提取核心创新 / 实验对比 / 公式，并做摘要提炼（mock 直接生成）
        first_chunk = chunks[0] if chunks else {"chunk_id": "", "bbox": [], "text": ""}
        elements = StructuredElements(
            summary=f"对 {len(paper_ids)} 篇论文进行结构化精读，核心围绕「{query}」。",
            core_innovation=AnchoredText(
                text=first_chunk.get("text", ""),
                anchor_bbox=first_chunk.get("bbox"),
                chunk_id=first_chunk.get("chunk_id"),
            ),
            methodology="Transformer 架构 / 自注意力机制，配合多轮提示（详见原文 chunk）。",
            experimental_results="在标准基准上相比基线取得一致提升，具体数值见原文献。",
            key_challenges="计算开销与长序列依赖仍是主要难点。",
        )
        draft = {
            "status": "SUCCESS",
            "structured_elements": elements.model_dump(),
            "qa_response": f"已基于证据链中 {len(paper_ids)} 篇论文完成精读并回答你的问题：「{query}」。",
        }
        payload = {"query": query, "paper_ids": paper_ids, "target_chunks": target_chunks, "extracted_elements": elements.model_dump()}
        output: SynthesisOutput = self.generate(payload, SynthesisOutput, draft)
        result = output.model_dump() | {"target_chunks": target_chunks}
        wm = self.remember(state, "read & structure papers", result, paper_ids=paper_ids)
        return {"last_output": result, "working_memory": wm}
