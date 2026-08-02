"""工具与底层资源统一封装（统一调度双图谱数据、外部工具连接）。

设计文档中所有工具在此注册并由 Supervisor 统一控制，防止 agent 故障滥用。
当前均为 mock 桩实现，后续可替换为真实 VectorRAG / GraphRAG / Neo4j / PDF.js。
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable

# --------------------------------------------------------------------------- #
# 内部 mock 数据
# --------------------------------------------------------------------------- #
MOCK_PAPERS: dict[str, dict[str, Any]] = {
    "p1": {"title": "Attention Is All You Need", "author": "Vaswani et al.", "year": 2017,
           "institute": "Google Brain", "reference_ids": [], "venue": "NeurIPS", "citation_count": 130000,
           "abstract": "Introduces the Transformer, a sequence model based solely on attention mechanisms."},
    "p2": {"title": "BERT: Pre-training of Deep Bidirectional Transformers", "author": "Devlin et al.", "year": 2019,
           "institute": "Google AI", "reference_ids": ["p1"], "venue": "NAACL", "citation_count": 110000,
           "abstract": "Pre-training deep bidirectional transformers for language understanding."},
    "p3": {"title": "Language Models are Few-Shot Learners (GPT-3)", "author": "Brown et al.", "year": 2020,
           "institute": "OpenAI", "reference_ids": ["p1", "p2"], "venue": "NeurIPS", "citation_count": 45000,
           "abstract": "Scaling up language models improves task-agnostic few-shot performance."},
    "p4": {"title": "LoRA: Low-Rank Adaptation of Large Language Models", "author": "Hu et al.", "year": 2021,
           "institute": "Microsoft", "reference_ids": ["p3"], "venue": "ICLR", "citation_count": 20000,
           "abstract": "Low-rank adaptation for efficient fine-tuning of large models."},
    "p5": {"title": "Chain-of-Thought Prompting Elicits Reasoning", "author": "Wei et al.", "year": 2022,
           "institute": "Google Research", "reference_ids": ["p3"], "venue": "NeurIPS", "citation_count": 12000,
           "abstract": "Intermediate reasoning steps significantly improve large model performance."},
}

MOCK_VENUES: dict[str, dict[str, Any]] = {
    "NeurIPS": {"topic": "machine learning", "level": "A", "acceptance": 0.26},
    "ICLR": {"topic": "deep learning", "level": "A", "acceptance": 0.31},
    "CVPR": {"topic": "computer vision", "level": "A", "acceptance": 0.23},
    "NAACL": {"topic": "NLP", "level": "A", "acceptance": 0.34},
    "Nature Communications": {"topic": "interdisciplinary", "level": "nature", "acceptance": 0.08},
}

# --------------------------------------------------------------------------- #
# 工具注册表
# --------------------------------------------------------------------------- #
_ToolFn = Callable[..., Any]


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, _ToolFn] = {}
        self._authorization: ContextVar[tuple[str, frozenset[str]] | None] = ContextVar(
            "tool_authorization", default=None
        )
        self._register_defaults()

    def _register_defaults(self) -> None:
        # VectorRAG：按语义检索论文
        self.register(
            "vector_rag",
            lambda query, top_k=10, filters=None: self._search(query, top_k, filters),
        )
        # GraphRAG：按引用图谱检索
        self.register("graph_rag", lambda query, top_k=10, filters=None: self._search(query, top_k, filters))
        # PDF.js 解析器：解析 PDF 并定位 chunk 坐标
        self.register("pdf_parser", lambda paper_id: self._parse_pdf(paper_id))
        # Neo4j 图谱扩展：共引 / 书目耦合
        self.register("graph_expand", lambda seed_ids, depth=2, relation="co-citation": self._expand(seed_ids, depth, relation))
        # 会议数据库：投稿匹配
        self.register("venue_db", lambda query: self._venue_query(query))
        # 证据链检查：核查引用是否存在于证据链
        self.register("evidence_check", lambda cited_ids, evidence: [c for c in cited_ids if c in evidence])
        # DPO 风格对齐模型
        self.register("dpo_align", lambda text, style: f"[{style} 风格对齐] {text}")

    def register(self, name: str, fn: _ToolFn) -> None:
        self._tools[name] = fn

    def call(self, name: str, **kwargs: Any) -> Any:
        if name not in self._tools:
            raise KeyError(f"未知工具: {name}")
        authorization = self._authorization.get()
        if authorization is not None:
            agent, allowed_tools = authorization
            if name not in allowed_tools:
                raise PermissionError(f"tool_authorization_denied: agent={agent}, tool={name}")
        return self._tools[name](**kwargs)

    @property
    def names(self) -> frozenset[str]:
        return frozenset(self._tools)

    @contextmanager
    def authorized_for(self, agent: str, allowed_tools: list[str]):
        """在单个 agent 执行期间启用 Supervisor 授予的最小工具权限。"""
        token = self._authorization.set((agent, frozenset(allowed_tools)))
        try:
            yield
        finally:
            self._authorization.reset(token)

    # ------------------------------------------------------------------ #
    # mock 实现
    # ------------------------------------------------------------------ #
    def _search(self, query: str, top_k: int = 10, filters: dict | None = None) -> list[dict]:
        q = query.lower()
        scored = []
        for pid, p in MOCK_PAPERS.items():
            blob = " ".join([p["title"], p["abstract"], p["author"], str(p["year"])]).lower()
            score = sum(1 for tok in q.split() if tok in blob)
            if filters:
                if filters.get("domain") and filters["domain"].lower() not in blob:
                    continue
                if filters.get("time_range"):
                    lo, hi = filters["time_range"]
                    if not (lo <= p["year"] <= hi):
                        continue
            scored.append((score, pid, p))
        scored.sort(key=lambda x: -x[0])
        return [
            {
                "paper_id": pid,
                "title": p["title"],
                "author": p["author"],
                "year": p["year"],
                "institute": p["institute"],
                "reference_ids": p["reference_ids"],
                "venue": p["venue"],
                "citation_count": p.get("citation_count", 0),
            }
            for _, pid, p in scored[:top_k]
        ]

    def _parse_pdf(self, paper_id: str) -> dict:
        p = MOCK_PAPERS.get(paper_id, {})
        return {
            "paper_id": paper_id,
            "chunks": [
                {"chunk_id": f"{paper_id}-c{i}", "page": i, "bbox": [100 + i, 200, 500, 400], "text": p.get("abstract", "")}
                for i in range(1, 4)
            ],
        }

    def _expand(self, seed_ids: list[str], depth: int = 2, relation: str = "co-citation") -> dict:
        nodes, edges = [], []
        for i, sid in enumerate(seed_ids):
            nodes.append({"id": sid, "label": MOCK_PAPERS.get(sid, {}).get("title", sid), "category": "seed", "read_priority": 1})
            for j, rid in enumerate(MOCK_PAPERS.get(sid, {}).get("reference_ids", [])):
                edges.append({"source": sid, "target": rid, "relation_type": "cites"})
                if rid not in nodes:
                    nodes.append({"id": rid, "label": MOCK_PAPERS.get(rid, {}).get("title", rid),
                                  "category": "related", "read_priority": j + 2})
        return {"nodes": nodes, "edges": edges}

    def _venue_query(self, query: str) -> list[dict]:
        q = query.lower()
        return [
            {"venue": name, "topic": v["topic"], "level": v["level"], "acceptance": v["acceptance"]}
            for name, v in MOCK_VENUES.items()
            if q in (name + " " + v["topic"]).lower()
        ] or [{"venue": n, **v} for n, v in MOCK_VENUES.items()]


# 全局工具单例，由 Supervisor 统一调度
tools = ToolRegistry()
