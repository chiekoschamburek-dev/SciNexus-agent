"""Supervisor Agent（全局中枢）：意图识别、任务规划、动态路由、异常处理。

mock 阶段使用规则映射；接入真实 LLM 后将识别函数替换为 structured output 即可。
"""
from __future__ import annotations

import uuid

# 意图 -> 路由计划（对应设计文档模块二~八）
INTENT_TABLE: dict[str, dict] = {
    "paper_search": {
        "description": "智能论文搜索",
        "required_agents": ["scout"],
        "steps": [{"agent": "scout", "action": "retrieve papers"}],
    },
    "similar_papers": {
        "description": "相似论文查询",
        "required_agents": ["scout", "librarian"],
        "steps": [
            {"agent": "scout", "action": "retrieve papers"},
            {"agent": "librarian", "action": "build research graph"},
        ],
    },
    "ai_reading": {
        "description": "AI 辅助论文阅读",
        "required_agents": ["synthesis"],
        "steps": [{"agent": "synthesis", "action": "read & structure papers"}],
    },
    "research_exploration": {
        "description": "科研探索",
        "required_agents": ["scout", "librarian", "research_design"],
        "steps": [
            {"agent": "scout", "action": "retrieve papers"},
            {"agent": "librarian", "action": "build research graph"},
            {"agent": "research_design", "action": "generate trend & proposal"},
        ],
    },
    "autonomous_research": {
        "description": "自主科研全流程",
        "required_agents": ["scout", "librarian", "research_design", "code_assistant", "writer", "critic"],
        "steps": [
            {"agent": "scout", "action": "retrieve papers"},
            {"agent": "librarian", "action": "build research graph"},
            {"agent": "research_design", "action": "generate proposal"},
            {"agent": "code_assistant", "action": "generate experiment code"},
            {"agent": "writer", "action": "write paper draft"},
            {"agent": "critic", "action": "review paper & match venue"},
        ],
    },
    "ai_writing": {
        "description": "AI 辅助科研撰写",
        "required_agents": ["writer", "critic"],
        "steps": [
            {"agent": "writer", "action": "write paper draft"},
            {"agent": "critic", "action": "review paper"},
        ],
    },
    "submission": {
        "description": "论文投稿",
        "required_agents": ["critic"],
        "steps": [{"agent": "critic", "action": "venue matching analysis"}],
    },
    "library_management": {
        "description": "个人文献库管理",
        "required_agents": ["librarian"],
        "steps": [{"agent": "librarian", "action": "manage personal literature library"}],
    },
}

# 关键词 -> 意图
KEYWORD_RULES: list[tuple[list[str], str]] = [
    (["投稿", "投到", "投递", "会议匹配", "期刊", "发表到", "投稿方案"], "submission"),
    (["自主科研", "自动科研", "全流程", "一键科研"], "autonomous_research"),
    (["相似论文", "对比", "赛道", "同方向", "区别", "差异对比"], "similar_papers"),
    (["阅读", "精读", "解读", "讲解", "总结这篇", "问答"], "ai_reading"),
    (["研究趋势", "科研探索", "探索", "前沿", "热点", "研究方向", "gap"], "research_exploration"),
    (["写论文", "撰写", "初稿", "改论文", "写作", "latex"], "ai_writing"),
    (["文献库", "管理", "归档", "图谱", "整理", "私域"], "library_management"),
    (["搜索", "检索", "查找", "找论文", "查询"], "paper_search"),
]

DEFAULT_INTENT = "paper_search"


def recognize_intent(user_query: str) -> dict:
    """意图识别（mock：关键词规则）。返回 {task_type, required_agents, description}。"""
    for keywords, task_type in KEYWORD_RULES:
        if any(k in user_query for k in keywords):
            info = INTENT_TABLE[task_type]
            return {
                "task_type": task_type,
                "required_agents": info["required_agents"],
                "description": info["description"],
            }
    info = INTENT_TABLE[DEFAULT_INTENT]
    return {
        "task_type": DEFAULT_INTENT,
        "required_agents": info["required_agents"],
        "description": info["description"],
    }


def build_task_plan(task_type: str) -> list[dict]:
    info = INTENT_TABLE[task_type]
    return [
        {"step": i + 1, "agent": s["agent"], "action": s["action"]}
        for i, s in enumerate(info["steps"])
    ]


def supervisor_node(state: dict) -> dict:
    """Supervisor 节点：识别意图 -> 生成任务计划 -> 建立任务状态。"""
    query = state["user_query"]
    intent = recognize_intent(query)
    plan = build_task_plan(intent["task_type"])

    task_id = f"task-{uuid.uuid4().hex[:8]}"
    intent["task_id"] = task_id

    wm = dict(state.get("working_memory") or {})
    wm["task_state"] = {"task_id": task_id, "current_agent": plan[0]["agent"] if plan else "", "status": "running"}
    if "session_context" not in wm:
        wm["session_context"] = []
    wm["session_context"].append({"agent": "supervisor", "action": "intent recognition",
                                  "result": {"task_type": intent["task_type"], "required_agents": intent["required_agents"]}})

    return {
        "intent": intent,
        "task_plan": plan,
        "plan_index": 0,
        "current_agent": plan[0]["agent"] if plan else "",
        "working_memory": wm,
        "errors": [],
    }


def route_edge(state: dict) -> str:
    """条件边：根据计划索引返回下一节点（agent 名 / finalize）。"""
    plan = state.get("task_plan") or []
    idx = state.get("plan_index") or 0
    if idx >= len(plan):
        return "finalize"
    return plan[idx]["agent"]


def route_node(state: dict) -> dict:
    """路由节点：推进计划索引，检测上一 agent 是否失败，并更新任务状态。"""
    plan = state.get("task_plan") or []
    idx = (state.get("plan_index") or 0) + 1
    last = state.get("last_output") or {}

    errors = list(state.get("errors") or [])
    # 异常处理：agent 返回 FAILED 时记录并跳过后续
    if last.get("status") == "FAILED":
        errors.append({"agent": state.get("current_agent", ""), "detail": last.get("reason", "agent failed")})

    next_agent = plan[idx]["agent"] if idx < len(plan) else ""
    wm = dict(state.get("working_memory") or {})
    wm["task_state"] = {
        "task_id": (state.get("intent") or {}).get("task_id", ""),
        "current_agent": next_agent,
        "status": "done" if idx >= len(plan) else "running",
    }
    return {"plan_index": idx, "current_agent": next_agent, "errors": errors, "working_memory": wm}


def finalize_node(state: dict) -> dict:
    """收尾节点：从工作记忆汇总最终响应。"""
    wm = state.get("working_memory") or {}
    outputs = wm.get("agent_outputs") or {}
    lines = [f"任务已完成，参与智能体: {state.get('intent', {}).get('required_agents', [])}"]
    for agent, out in outputs.items():
        status = out.get("status", "")
        summary = {
            "scout": f"检索到 {len(out.get('retrieved_papers', []))} 篇论文",
            "synthesis": out.get("structured_elements", {}).get("summary", ""),
            "librarian": f"构建图谱: {len(out.get('graph_data', {}).get('nodes', []))} 节点 / {len(out.get('graph_data', {}).get('edges', []))} 边",
            "research_design": out.get("proposal", {}).get("title", ""),
            "code_assistant": f"生成 {len(out.get('code_snippets', []))} 段代码",
            "writer": f"撰写章节: {out.get('written_content', {}).get('section_name', '')}",
            "critic": f"审稿决策: {out.get('review_report', {}).get('decision', '')}",
        }.get(agent, "")
        lines.append(f"[{agent}] {status} - {summary}")

    errors = state.get("errors") or []
    if errors:
        lines.append(f"警告: {len(errors)} 个 agent 返回失败 -> {errors}")

    wm["task_state"]["status"] = "done"
    return {"final_response": "\n".join(lines), "working_memory": wm}
