"""Scout Agent（信息收集）：跨数据源精准检索与排序、多路检索校验。"""
from __future__ import annotations

from research_assistant.agents.base import BaseAgent
from research_assistant.llm import LLMProvider
from research_assistant.schemas import RetrievedPaper, ScoutOutput
from research_assistant.tools import tools

SYSTEM_PROMPT = (
    "你是一个极其严谨的学术情报分析师。你的任务是将用户的模糊检索需求拆解为包含【必须包含条件】、"
    "【可选关键词】和【排他条件】的逻辑检索树。检索到候选文献后，你必须依据用户的原始意图对 Top-K "
    "文献逐篇进行 Checklist 比对，严格输出匹配等级（Perfect / Partial / Weak）及支撑证据段落，"
    "严禁凭空推荐无关文献。"
)


class ScoutAgent(BaseAgent):
    name = "scout"

    def __init__(self, llm: LLMProvider) -> None:
        super().__init__(llm)
        self.system_prompt = SYSTEM_PROMPT

    def run(self, state: dict) -> dict:
        query = state["user_query"]

        # 1. 拆解检索条件（纯提示词工程；mock 阶段用关键词切分代替 LLM）
        core_topics = [t.strip() for t in query.replace("和", " ").replace("，", " ").replace(",", " ").split() if t.strip()][:3]
        filters = {"core_topics": core_topics, "time_range": [2015, 2025], "domain": None}

        # 2. 并发调用 VectorRAG 与 GraphRAG 召回候选集（多路检索校验）
        top_k = 10
        vector_hits = tools.call("vector_rag", query=query, top_k=top_k, filters=filters)
        graph_hits = tools.call("graph_rag", query=query, top_k=top_k, filters=filters)

        # 3. 合并去重、逐篇 Checklist 比对标注匹配等级
        seen: dict[str, dict] = {}
        for hit in vector_hits + graph_hits:
            seen.setdefault(hit["paper_id"], hit)

        papers: list[RetrievedPaper] = []
        for hit in seen.values():
            blob = (hit["title"] + hit["author"] + hit.get("venue", "")).lower()
            if any(t in blob for t in core_topics):
                level = "PERFECT"
            elif core_topics:
                level = "PARTIAL"
            else:
                level = "WEAK"
            papers.append(
                RetrievedPaper(
                    paper_id=hit["paper_id"],
                    title=hit["title"],
                    author=hit["author"],
                    year=hit["year"],
                    institute=hit.get("institute"),
                    reference_ids=hit.get("reference_ids", []),
                    match_level=level,
                    evidence_snippet=hit.get("venue", ""),
                )
            )

        draft = {"status": "SUCCESS", "retrieved_papers": [p.model_dump() for p in papers]}
        payload = {"query": query, "filters": filters, "candidates": [p.model_dump() for p in papers]}
        output: ScoutOutput = self.generate(payload, ScoutOutput, draft)
        wm = self.remember(state, "retrieve papers", output.model_dump(), paper_ids=[p.paper_id for p in output.retrieved_papers])
        return {"last_output": output.model_dump(), "working_memory": wm}
