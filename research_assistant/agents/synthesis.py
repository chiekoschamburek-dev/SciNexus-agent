"""Knowledge Synthesis（知识综合）：深度阅读与结构化解析单篇或多篇论文。"""
from __future__ import annotations

from research_assistant.agents.base import BaseAgent
from research_assistant.llm import LLMProvider
from research_assistant.schemas import AnchoredText, StructuredElements, SynthesisOutput
from research_assistant.tools import tools

SYSTEM_PROMPT = (
    "你是一位深度阅读专家，专注于从学术论文中提取结构化知识：\n"
    "\n"
    "【分析维度】\n"
    "1. 核心创新点：识别方法论突破、理论贡献、应用场景拓展\n"
    "2. 实验设计：数据集选择、基线对比、评价指标合理性\n"
    "3. 技术细节：关键公式推导、算法复杂度、实现难点\n"
    "4. 局限性分析：假设条件、适用范围、潜在缺陷\n"
    "\n"
    "【输出要求】\n"
    "- 使用 Markdown 格式组织内容，包含目录导航\n"
    "- 关键结论必须标注原文位置（页码/段落）\n"
    "- 提供跨文档对比表格，突出异同点\n"
    "- 生成可执行的问答对，支持后续交互\n"
    "\n"
    "【禁止事项】\n"
    "严禁虚构论文中的实验数据或结论；不得遗漏关键的方法论细节；禁止将不同论文的内容混淆或张冠李戴；"
    "不允许使用主观臆测替代客观分析；不得忽略原文中的重要限制条件和假设。"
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

        # SOP1. 预处理：PDF.js 解析全文，建立章节索引和图表坐标映射
        chunks = []
        for pid in paper_ids:
            parsed = tools.call("pdf_parser", paper_id=pid)
            chunks.extend(parsed.get("chunks", []))
        target_chunks = [c["chunk_id"] for c in chunks[:6]]

        # SOP2. 要素抽取：并行提取创新点、实验数据、数学公式、参考文献
        # SOP3. 结构重组：按"背景 -> 方法 -> 实验 -> 结论"框架组织（mock 生成 Markdown 目录+对比表+FAQ）
        first_chunk = chunks[0] if chunks else {"chunk_id": "", "bbox": [], "text": ""}
        comparison_table = "\n".join(f"| {pid} | 创新点 | 实验设计 | 结论 |" for pid in paper_ids)
        elements = StructuredElements(
            summary=f"对 {len(paper_ids)} 篇论文进行结构化精读，核心围绕「{query}」。",
            core_innovation=AnchoredText(
                text=first_chunk.get("text", ""),
                anchor_bbox=first_chunk.get("bbox"),
                chunk_id=first_chunk.get("chunk_id"),
            ),
            methodology="## 方法\nTransformer 架构 / 自注意力机制（原文第 2 节，详见 chunk）。",
            experimental_results=f"## 实验\n跨文档对比表：\n{comparison_table}",
            key_challenges="## 局限\n计算开销与长序列依赖仍是主要难点（原文 Limitations 节）。",
        )
        draft = {
            "status": "SUCCESS",
            "structured_elements": elements.model_dump(),
            "qa_response": (
                f"已基于证据链中 {len(paper_ids)} 篇论文完成精读并回答你的问题：「{query}」。\n"
                "FAQ：\n- 该方向的核心创新是什么？\n- 各方法的实验设置有何异同？（见对比表）"
            ),
        }
        payload = {"query": query, "paper_ids": paper_ids, "target_chunks": target_chunks, "extracted_elements": elements.model_dump()}
        output: SynthesisOutput = self.generate(payload, SynthesisOutput, draft)
        result = output.model_dump() | {"target_chunks": target_chunks}
        wm = self.remember(state, "read & structure papers", result, paper_ids=paper_ids)
        return {"last_output": result, "working_memory": wm}
