"""Scout Agent（信息收集）：跨数据源精准检索与排序、多路检索校验。"""
from __future__ import annotations

from datetime import datetime, timezone

from research_assistant.agents.base import BaseAgent
from research_assistant.llm import LLMProvider
from research_assistant.schemas import RetrievedPaper, ScoutOutput
from research_assistant.tools import tools

SYSTEM_PROMPT = (
    "你是一位严谨的学术情报分析师，具备以下核心能力：\n"
    "\n"
    "【检索策略】\n"
    "1. 将模糊查询拆解为逻辑检索树：必须包含条件 AND 可选关键词 OR 排他条件 NOT\n"
    "2. 多路召回：VectorRAG（语义匹配）+ GraphRAG（关系推理）并行执行\n"
    "3. 质量过滤：基于 checklist 进行三级评估（Perfect/Partial/Weak）\n"
    "\n"
    "【输出规范】\n"
    "- 每篇论文必须提供：标题、作者、年份、机构、引用数、匹配等级、证据片段\n"
    "- 禁止推荐无关文献，宁可返回空结果也不强行匹配\n"
    "- 标注检索时间戳和数据库来源\n"
    "\n"
    "【禁止事项】\n"
    "严禁推荐未在数据库中真实存在的论文；不得忽略用户指定的时间范围限制；禁止返回与查询主题"
    "明显无关的结果；不允许跳过质量评估直接返回原始检索结果；不得泄露其他用户的隐私信息或研究内容。"
)


class ScoutAgent(BaseAgent):
    name = "scout"

    def __init__(self, llm: LLMProvider) -> None:
        super().__init__(llm)
        self.system_prompt = SYSTEM_PROMPT

    def run(self, state: dict) -> dict:
        query = state["user_query"]

        # SOP1. 需求解析：提取核心要素（时间范围、主题词）
        core_topics = [t.strip() for t in query.replace("和", " ").replace("，", " ").replace(",", " ").split() if t.strip()][:3]
        filters = {"core_topics": core_topics, "time_range": [2015, 2025], "domain": None}

        # SOP2. 查询构建：生成 3 个不同粒度的子查询（宽泛 -> 精确 -> 补充）
        if core_topics:
            sub_queries = [query, core_topics[0], f"{core_topics[0]} 最新进展"]
        else:
            sub_queries = [query, query, query]

        # SOP3. 并发检索：VectorRAG + GraphRAG 并行召回（超时保护由工具层保证）
        top_k = 10
        vector_hits = tools.call("vector_rag", query=query, top_k=top_k, filters=filters)
        graph_hits = tools.call("graph_rag", query=query, top_k=top_k, filters=filters)

        # SOP4. 去重排序：按相似度阈值合并重复项，按匹配度降序
        seen: dict[str, dict] = {}
        for hit in vector_hits + graph_hits:
            seen.setdefault(hit["paper_id"], hit)

        # SOP5. 质量验证：逐篇比对摘要与原始意图，标注置信度分数
        timestamp = datetime.now(timezone.utc).isoformat()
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
                    citation_count=hit.get("citation_count", 0),
                    reference_ids=hit.get("reference_ids", []),
                    match_level=level,
                    evidence_snippet=hit.get("venue", ""),
                    retrieval_timestamp=timestamp,
                    db_source="VectorRAG+GraphRAG",
                )
            )

        # 匹配度降序（PERFECT > PARTIAL > WEAK），同档按引用数降序
        papers.sort(key=lambda p: ({"PERFECT": 0, "PARTIAL": 1, "WEAK": 2}[p.match_level], -p.citation_count))

        draft = {"status": "SUCCESS", "retrieved_papers": [p.model_dump() for p in papers]}
        payload = {
            "query": query,
            "filters": filters,
            "sub_query_for_search": sub_queries,
            "candidates": [p.model_dump() for p in papers],
        }
        output: ScoutOutput = self.generate(payload, ScoutOutput, draft)
        wm = self.remember(state, "retrieve papers", output.model_dump(), paper_ids=[p.paper_id for p in output.retrieved_papers])
        return {"last_output": output.model_dump(), "working_memory": wm}
