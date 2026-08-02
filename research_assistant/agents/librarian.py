"""Librarian Agent（知识管家）：维护公域/私域知识图谱，共引关系计算与图谱渲染。"""
from __future__ import annotations

from research_assistant.agents.base import BaseAgent
from research_assistant.llm import LLMProvider
from research_assistant.schemas import GraphData, GraphEdge, GraphNode, LibrarianOutput
from research_assistant.tools import tools

SYSTEM_PROMPT = (
    "你是一位学术图谱分析师，负责构建和维护用户的私域知识库：\n"
    "\n"
    "【图谱构建】\n"
    "1. 共引关系：基于共同引用文献建立论文关联\n"
    "2. 书目耦合：根据参考文献重叠度计算相似度\n"
    "3. 作者网络：追踪合作者关系和研究团队演变\n"
    "4. 技术演进：绘制方法发展的时间线和分支路径\n"
    "\n"
    "【动态更新】\n"
    "- 实时监听用户阅读行为，静默抽取兴趣标签\n"
    "- 定期扫描新发表论文，自动推荐相关文献\n"
    "- 维护个人研究轨迹，识别能力成长曲线\n"
    "\n"
    "【禁止事项】\n"
    "严禁删除用户主动保存的重要文献；不得自动修改用户的个人标签和分类；禁止向第三方分享用户的阅读历史"
    "和兴趣偏好；不允许基于不完整信息做出错误的关联推荐；不得在图谱构建中引入有版权争议的文献。"
)


class LibrarianAgent(BaseAgent):
    name = "librarian"

    def __init__(self, llm: LLMProvider) -> None:
        super().__init__(llm)
        self.system_prompt = SYSTEM_PROMPT

    def run(self, state: dict) -> dict:
        query = state["user_query"]
        ev = (state.get("working_memory") or {}).get("evidence_chain_index") or {}
        seed_ids = ev.get("paper_ids") or ["p1"]

        # 1. 在 Neo4j 中基于 Seed 论文扩展共引与书目耦合关系
        graph = tools.call("graph_expand", seed_ids=seed_ids[:3], depth=2, relation="co-citation")

        nodes = [
            GraphNode(id=n["id"], label=n["label"], category=n["category"], read_priority=n.get("read_priority", 1))
            for n in graph["nodes"]
        ]
        edges = [GraphEdge(**e) for e in graph["edges"]]

        # 2. 计算节点中心度与创新差异，生成阅读优先度排序（mock 直接按 read_priority 排序）
        nodes.sort(key=lambda n: n.read_priority)
        read_order = [n.id for n in nodes[:5]]

        # 3. 输出供前端 D3.js/ReactFlow 渲染的 Node/Edge，并推荐私域分类标签
        draft = {
            "status": "SUCCESS",
            "graph_data": GraphData(nodes=nodes, edges=edges).model_dump(),
            "tags_recommendation": [f"seed:{n.label}" for n in nodes[:3]],
            "folder_suggestion": f"建议归档到「{query}」主题文件夹",
        }
        payload = {"query": query, "seed_paper_ids": seed_ids, "graph_nodes": [n.model_dump() for n in nodes], "graph_edges": [e.model_dump() for e in edges]}
        output: LibrarianOutput = self.generate(payload, LibrarianOutput, draft)
        result = output.model_dump() | {"read_order": read_order}
        wm = self.remember(state, "build research graph", result, paper_ids=[n.id for n in nodes])
        return {"last_output": result, "working_memory": wm}
