# 多智能体科研助手（LangGraph 实现）

依据《多智能体设计文档》用 [LangGraph](https://langchain-ai.github.io/langgraph/) 实现的科研多智能体架构。当前为 **mock 模式**（不依赖任何外部 LLM / 数据库即可运行），预留了 OpenAI 兼容的真实 LLM 接入与工具实现接口，尚未编写前端。

## 架构总览

```
                          ┌─────────────────────────┐
    用户自然语言 ────────► │   Supervisor 全局中枢     │  意图识别 + 任务规划 + 动态路由
                          └───────────┬─────────────┘
                                      │ 按 task_plan 路由
        ┌──────────────┬──────────────┼──────────────┬───────────────┐
        ▼              ▼              ▼              ▼               ▼
   Scout           Synthesis      Librarian     Research Design  Code Assistant
   (信息收集)      (知识综合)     (知识管家)      (研究设计)        (代码辅助)
        │              │              │              │               │
        │              └──────────────┼──────────────┘               │
        ▼                             ▼                              ▼
        └────────────────────────►  Writer ◄──────────────────  Critic
                                     (论文写作)                   (审查与决策)
                                      │
                   每个 agent 完成 ──► Supervisor 推进 plan_index ◄── 异常检测与恢复
                                      │
                                      ▼
                                   Finalize（汇总 final_response）
```

- **Supervisor（全局中枢）**：独立 LLM 直接处理用户输入、全局记忆和工作状态，生成计划并动态路由；统一授权工具，检测异常后执行恢复策略。
- **Global Working Memory**：`session_context`（会话上下文）、`evidence_chain_index`（学术证据链索引）、`task_state`（任务状态）、`agent_outputs`（各 agent 中间产物），由所有 agent 增量合并共享。

### 七个智能体

| 名称 | 定位 | 对应模块 |
| --- | --- | --- |
| `scout` | 跨数据源精准检索、多路检索校验、匹配等级标注 | 模块二 智能论文搜索 / 模块三 / 模块五 |
| `synthesis` | 论文精读、细粒度结构化要素萃取、QA 问答 | 模块四 AI 辅助论文阅读 |
| `librarian` | 公域/私域知识图谱维护、共引关系计算、阅读优先度排序 | 模块三 / 模块五 / 模块八 |
| `research_design` | 科研探索、创新假设生成、实验方案与课题 proposal | 模块五 科研探索 |
| `code_assistant` | 基于 proposal 生成可复现代码（模块化+配置+测试+环境） | 模块五（自主科研） |
| `writer` | 基于证据链撰写/修改高可信度论文草稿（LaTeX） | 模块六 AI 辅助科研撰写 |
| `critic` | 模拟顶会审稿：事实核查、格式审计、学术打分、投稿匹配决策 | 模块六 / 模块七 |

### 意图 → 路由计划

| 意图 | 参与智能体 |
| --- | --- |
| `paper_search`（智能论文搜索） | scout |
| `similar_papers`（相似论文查询） | scout → librarian |
| `ai_reading`（AI 辅助阅读） | synthesis |
| `research_exploration`（科研探索） | scout → librarian → research_design |
| `autonomous_research`（自主科研全流程） | scout → librarian → research_design → code_assistant → writer → critic |
| `ai_writing`（AI 辅助撰写） | writer → critic |
| `submission`（论文投稿） | critic |
| `library_management`（文献库管理） | librarian |

## 快速开始

```powershell
# 环境要求：Python 3.11+
pip install -r requirements.txt

# mock 模式运行（无需任何 API key）
python -m research_assistant "帮我分析Transformer领域近五年的研究趋势"

# 其他示例
python -m research_assistant "启动自主科研模式完成全流程"
python -m research_assistant "帮我把这篇论文投到合适的会议"
python -m research_assistant "帮我把文献库里的论文按方向归档"
```

## 项目结构

```
research_assistant/
├── config.py          # 全局配置（读取环境变量）
├── state.py           # Global Working Memory 与 LangGraph 图状态
├── schemas.py         # 各智能体输入/输出 Pydantic Schema（严格对照设计文档）
├── llm.py             # LLM 接入层：MockProvider / OpenAIChatProvider / OllamaProvider
├── supervisor.py      # Supervisor 中枢：意图识别 + 任务规划 + 路由 + 异常处理
├── graph.py           # LangGraph 图组装（StateGraph + 条件边循环）
├── tools/
│   └── registry.py    # 工具统一封装：VectorRAG / GraphRAG / PDF.js / Neo4j / 会议库 / DPO 对齐
├── agents/
│   ├── base.py            # BaseAgent：system prompt + 工作记忆合并
│   ├── scout.py           # 信息收集智能体
│   ├── synthesis.py       # 知识综合智能体
│   ├── librarian.py       # 知识管家智能体
│   ├── research_design.py # 研究设计智能体
│   ├── code_assistant.py  # 代码辅助智能体
│   ├── writer.py          # 论文写作智能体
│   └── critic.py          # 论文审查与决策智能体
└── __main__.py        # CLI 入口
```

## 接入真实 LLM（三种方式）

当前各智能体按设计文档采用**纯提示词工程**（`agents/*.py` 顶部的 `SYSTEM_PROMPT`）。支持三种接入方式（`LLM_PROVIDER`）：

```powershell
# ── 方式一：本地 Ollama（LLM_PROVIDER=ollama，推荐离线/无 API key）──
$env:LLM_PROVIDER = "ollama"
$env:OLLAMA_MODEL = "qwen2.5:7b"          # 本机已拉取的模型
# 前提：ollama serve 已启动，且 ollama pull qwen2.5:7b

# ── 方式二：OpenAI 兼容 API（LLM_PROVIDER=openai，OpenAI/DeepSeek/通义等）──
$env:LLM_PROVIDER = "openai"
$env:OPENAI_API_KEY = "sk-..."
$env:OPENAI_BASE_URL = "https://api.deepseek.com/v1"   # 可选
$env:LLM_MODEL = "deepseek-chat"                       # 可选

# ── 方式三：复制 .env.example 为 .env 并按需填写（推荐，已被 .gitignore 忽略）──
Copy-Item .env.example .env

python -m research_assistant "帮我分析Transformer领域近五年的研究趋势"
```

> 说明：`load_dotenv` 不会覆盖已设置的终端环境变量（终端变量优先级更高）。mock 模式为默认值，无需任何配置即可运行。

### Ollama 本地部署的硬件要求

以 `qwen2.5:7b`（Ollama 默认 Q4_K_M 量化，约 4.7GB）为例：

| 配置 | 要求 | 说明 |
| --- | --- | --- |
| 内存（RAM） | ≥ 8GB 空闲，建议 16GB | 模型 4.7GB + 上下文 KV cache 与系统开销 |
| 显卡（GPU） | VRAM ≥ 8GB 最佳；6GB 可运行 | 模型无法整卡装载时自动把剩余层放 CPU 执行 |
| 纯 CPU 运行 | 建议 8 核以上 | 速度约 5~15 token/s，可接受但不推荐大任务 |
| 推荐配置 | 12GB+ VRAM 或 32GB RAM | 全量 GPU 卸载，接近云端推理速度 |

> 例：RTX 5060 Laptop（4GB VRAM）+ 16GB RAM + i9-14900HX 可运行 qwen2.5:7b，但模型约 4.7GB 装不下 4GB 显存，大部分层会跑在 CPU 上，**单次智能体调用约 40~60s**（已实测），6-agent 自主科研全流程约需 5 分钟。若追求速度，可改用更小的 `qwen2.5:3b` 或 `deepseek-r1:1.5b`。

- `llm.py` 提供 `MockProvider` / `OpenAIChatProvider` / `OllamaProvider` 三种实现，均通过 JSON Schema 结构化输出；各 agent 通过 `BaseAgent.generate()` 统一走 LLM 层（mock 模式直接回显占位数据）。
- `supervisor.py` 使用 `SupervisorDecision` JSON Schema 约束独立的 Supervisor LLM：真实模式由其直接生成计划，mock 模式才使用离线规则生成同一结构化决策。规划失败会安全终止，不会静默退回关键词路由。
- Supervisor 是状态机控制节点。每个 agent 完成后都回到 Supervisor；工具仅能在当前计划步骤的白名单内调用。授权异常会阻断任务，网络/工具/结构化输出异常重试一次，其余业务失败记录后跳过当前步骤。

## 后续待实现（未包含在本版本）

- 前端（设计文档为 PDF.js 高亮锚点 / D3.js / ReactFlow 图谱渲染预留了 `anchor_bbox`、`nodes/edges` 等字段）
- 真实 VectorRAG / GraphRAG 检索、Neo4j 图谱、会议数据库接入（见 `tools/registry.py` 中的桩实现）
- 会话级检查点已在 `graph.py` 启用 `InMemorySaver`，可升级为持久化存储
