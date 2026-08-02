"""Supervisor 控制平面：LLM 规划、状态机控制、工具授权与异常恢复。"""
from __future__ import annotations

import uuid
from typing import Any

from research_assistant.llm import LLMProvider, MockProvider, get_supervisor_llm
from research_assistant.schemas import SupervisorDecision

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

# mock 路径的离线授权数据。真实路径由 Supervisor LLM 在受约束 schema 内生成。
MOCK_AGENT_TOOLS: dict[str, list[str]] = {
    "scout": ["vector_rag", "graph_rag"],
    "synthesis": ["pdf_parser"],
    "librarian": ["graph_expand"],
    "research_design": [],
    "code_assistant": [],
    "writer": ["pdf_parser", "dpo_align"],
    "critic": ["venue_db", "evidence_check"],
}

SUPERVISOR_PROMPT = """你是科研助手的 Supervisor 控制平面，不执行任何科研子任务。
直接处理用户请求，并基于提供的全局工作记忆和当前任务状态，输出一个最小、可执行的任务计划。

你只能选择已注册 agent：scout、synthesis、librarian、research_design、code_assistant、writer、critic。
每个步骤必须声明该 agent 完成本步骤实际需要的工具授权；可用工具只有：
vector_rag、graph_rag、pdf_parser、graph_expand、venue_db、evidence_check、dpo_align。

【各 agent 实现硬编码依赖的最小工具集，授权时必须包含，否则该 agent 会因缺少工具而执行失败】
- scout: vector_rag, graph_rag
- synthesis: pdf_parser
- librarian: graph_expand
- research_design: （无需工具）
- code_assistant: （无需工具）
- writer: pdf_parser, dpo_align
- critic: venue_db, evidence_check

遵循最小权限原则（可在上述最小集基础上按需增加），不能为未计划的 agent 授权，不要重复无意义步骤。根据上游依赖排序步骤。
你是控制节点，计划必须直接回应用户的当前意图。只返回符合给定 JSON Schema 的结果。"""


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


def _mock_decision(query: str) -> dict[str, Any]:
    """只供 MockProvider 使用的确定性控制决策。"""
    intent = recognize_intent(query)
    return {
        "task_type": intent["task_type"],
        "description": intent["description"],
        "steps": [
            {
                "agent": step["agent"],
                "action": step["action"],
                "authorized_tools": MOCK_AGENT_TOOLS[step["agent"]],
            }
            for step in build_task_plan(intent["task_type"])
        ],
    }


class Supervisor:
    """状态机控制节点。

    同一节点负责初始的 LLM 规划，以及每个 agent 结束后的状态推进、异常分类和恢复。
    """

    max_retries = 1

    def __init__(self, llm: LLMProvider | None = None) -> None:
        self.llm = llm or get_supervisor_llm()

    def run(self, state: dict) -> dict:
        if not state.get("intent"):
            return self._start_task(state)
        return self._control_after_agent(state)

    def _start_task(self, state: dict) -> dict:
        query = state["user_query"]
        payload: dict[str, Any] = {
            "user_query": query,
            "working_memory": state.get("working_memory") or {},
            "current_task_state": (state.get("working_memory") or {}).get("task_state") or {},
        }
        if isinstance(self.llm, MockProvider):
            payload["_mock_data"] = _mock_decision(query)

        try:
            decision = self.llm.complete(SUPERVISOR_PROMPT, payload, SupervisorDecision)
        except Exception as exc:
            return self._planning_failure(state, exc)

        task_id = f"task-{uuid.uuid4().hex[:8]}"
        plan = [
            {
                "step": index,
                "agent": step.agent,
                "action": step.action,
                "authorized_tools": list(step.authorized_tools),
            }
            for index, step in enumerate(decision.steps, start=1)
        ]
        required_agents = list(dict.fromkeys(step["agent"] for step in plan))
        intent = {
            "task_id": task_id,
            "task_type": decision.task_type,
            "description": decision.description,
            "required_agents": required_agents,
        }
        authorizations = {step["agent"]: step["authorized_tools"] for step in plan}
        wm = dict(state.get("working_memory") or {})
        session = list(wm.get("session_context") or [])
        session.append(
            {
                "agent": "supervisor",
                "action": "llm_plan_and_tool_authorization",
                "result": {"task_type": decision.task_type, "plan": plan, "authorizations": authorizations},
            }
        )
        wm["session_context"] = session
        wm["task_state"] = {"task_id": task_id, "current_agent": plan[0]["agent"], "status": "running"}
        return {
            "intent": intent,
            "task_plan": plan,
            "tool_authorizations": authorizations,
            "plan_index": 0,
            "current_agent": plan[0]["agent"],
            "working_memory": wm,
            "errors": [],
            "recovery": {},
        }

    def _planning_failure(self, state: dict, exc: Exception) -> dict:
        """规划模型不可用时阻断任务，绝不静默回退到硬编码路由。"""
        wm = dict(state.get("working_memory") or {})
        session = list(wm.get("session_context") or [])
        error = {"agent": "supervisor", "category": "planning_failure", "detail": str(exc)}
        session.append({"agent": "supervisor", "action": "planning_failure", "result": error})
        wm["session_context"] = session
        wm["task_state"] = {"task_id": "", "current_agent": "", "status": "failed"}
        return {"task_plan": [], "current_agent": "", "working_memory": wm, "errors": [error]}

    def _control_after_agent(self, state: dict) -> dict:
        plan = state.get("task_plan") or []
        index = state.get("plan_index") or 0
        if index >= len(plan):
            return {}

        output = state.get("last_output") or {}
        failure = self._detect_failure(output)
        errors = list(state.get("errors") or [])
        recovery = dict(state.get("recovery") or {})
        wm = dict(state.get("working_memory") or {})
        session = list(wm.get("session_context") or [])

        if failure is None:
            next_index = index + 1
            action = "advance"
        elif failure["category"] == "partial_result":
            errors.append(failure)
            next_index = index + 1
            action = "continue_with_partial_result"
        else:
            failure["agent"] = state.get("current_agent", plan[index]["agent"])
            errors.append(failure)
            attempt = int(recovery.get(str(index), 0))
            if failure["category"] == "authorization_denied":
                next_index = len(plan)
                action = "block_for_authorization"
            elif failure["category"] in {"transient_failure", "tool_failure", "llm_output_failure"} and attempt < self.max_retries:
                recovery[str(index)] = attempt + 1
                next_index = index
                action = "retry"
            else:
                next_index = index + 1
                action = "skip_failed_step"

        next_agent = plan[next_index]["agent"] if next_index < len(plan) else ""
        status = "blocked" if action == "block_for_authorization" else ("done" if not next_agent else "running")
        wm["task_state"] = {
            "task_id": (state.get("intent") or {}).get("task_id", ""),
            "current_agent": next_agent,
            "status": status,
        }
        session.append(
            {
                "agent": "supervisor",
                "action": "state_transition",
                "result": {"from_agent": state.get("current_agent", ""), "decision": action, "next_agent": next_agent, "failure": failure},
            }
        )
        wm["session_context"] = session
        return {
            "plan_index": next_index,
            "current_agent": next_agent,
            "working_memory": wm,
            "errors": errors,
            "recovery": recovery,
        }

    @staticmethod
    def _detect_failure(output: dict) -> dict[str, str] | None:
        status = output.get("status")
        if status == "SUCCESS" or not status:
            return None
        if status == "PARTIAL":
            return {"agent": "", "category": "partial_result", "detail": output.get("reason", "agent returned partial result")}
        reason = str(output.get("reason") or output.get("error") or "agent returned FAILED")
        lower = reason.lower()
        if "authorization" in lower or "permission" in lower:
            category = "authorization_denied"
        elif any(token in lower for token in ("timeout", "connection", "temporar", "unavailable")):
            category = "transient_failure"
        elif any(token in lower for token in ("validation", "schema", "json", "parse")):
            category = "llm_output_failure"
        elif "tool" in lower or "unknown" in lower:
            category = "tool_failure"
        else:
            category = "agent_failure"
        return {"agent": "", "category": category, "detail": reason}


def supervisor_node(state: dict) -> dict:
    """兼容直接调用；生产图应复用 ``Supervisor`` 实例。"""
    return Supervisor().run(state)


def route_edge(state: dict) -> str:
    """条件边：Supervisor 已写入当前控制状态，此函数只读取状态。"""
    plan = state.get("task_plan") or []
    idx = state.get("plan_index") or 0
    if idx >= len(plan):
        return "finalize"
    return plan[idx]["agent"]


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

    task_state = dict(wm.get("task_state") or {})
    if task_state.get("status") != "blocked":
        task_state["status"] = "done"
    wm["task_state"] = task_state
    return {"final_response": "\n".join(lines), "working_memory": wm}
