"""各智能体输入/输出 Schema（严格对照多智能体设计文档）。"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Status = Literal["SUCCESS", "FAILED"]


# --------------------------------------------------------------------------- #
# 1. Scout Agent（信息收集）
# --------------------------------------------------------------------------- #
class ScoutInput(BaseModel):
    user_query: str
    time_range: list[int] = Field(default_factory=list, description="[start_year, end_year]")
    venue_level: str | None = None
    core_topics: list[str] = Field(default_factory=list)
    domain: str | None = None


class ScoutFilters(BaseModel):
    core_topics: list[str] = Field(default_factory=list)
    time_range: list[int] = Field(default_factory=list)
    venue_level: str | None = None
    author: str | None = None
    domain: str | None = None


class ScoutInternals(BaseModel):
    raw_query: str
    filters: ScoutFilters
    sub_query_for_search: list[str] = Field(default_factory=list)


class RetrievedPaper(BaseModel):
    paper_id: str
    title: str
    author: str
    year: int
    institute: str | None = None
    reference_ids: list[str] = Field(default_factory=list)
    match_level: Literal["PERFECT", "PARTIAL", "WEAK"]
    evidence_snippet: str


class ScoutOutput(BaseModel):
    status: Status
    retrieved_papers: list[RetrievedPaper] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# 2. Knowledge Synthesis（知识综合）
# --------------------------------------------------------------------------- #
class SynthesisInput(BaseModel):
    user_query: str
    paper_ids: list[str] = Field(default_factory=list)


class SynthesisInternals(BaseModel):
    raw_query: str
    target_chunks: list[str] = Field(default_factory=list)
    extraction_schema: list[str] = Field(
        default_factory=lambda: ["core_innovation", "methodology", "experimental_results", "key_challenges"]
    )


class AnchoredText(BaseModel):
    text: str
    anchor_bbox: list[int] | None = None
    chunk_id: str | None = None


class StructuredElements(BaseModel):
    summary: str
    core_innovation: AnchoredText
    methodology: str
    experimental_results: str
    key_challenges: str


class SynthesisOutput(BaseModel):
    status: Status
    structured_elements: StructuredElements
    qa_response: str


# --------------------------------------------------------------------------- #
# 3. Librarian Agent（知识管家）
# --------------------------------------------------------------------------- #
class LibrarianInput(BaseModel):
    user_query: str
    seed_paper_ids: list[str] = Field(default_factory=list, description="图谱起点")


class LibrarianInternals(BaseModel):
    graph_type: Literal["co-citation", "bibliographic_coupling"] = "co-citation"
    depth: int = 2
    user_history_interests: list[str] = Field(default_factory=list)


class GraphNode(BaseModel):
    id: str
    label: str
    category: Literal["seed", "related"]
    read_priority: int = 1


class GraphEdge(BaseModel):
    source: str
    target: str
    relation_type: Literal["cites", "same_method", "co-cited", "coupled"]


class GraphData(BaseModel):
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)


class LibrarianOutput(BaseModel):
    status: Status
    graph_data: GraphData
    tags_recommendation: list[str] = Field(default_factory=list)
    folder_suggestion: str | None = None


# --------------------------------------------------------------------------- #
# 4. Research Design（研究设计）
# --------------------------------------------------------------------------- #
class ResearchDesignInput(BaseModel):
    user_query: str


class NoveltyAnalysis(BaseModel):
    level: Literal["high", "medium", "low"]
    comparison_with_existing_work: str
    innovation_type: list[str] = Field(default_factory=list)


class ExperimentalDesign(BaseModel):
    datasets: list[str] = Field(default_factory=list)
    baselines: list[str] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=list)


class ResearchDesignOutput(BaseModel):
    status: Status
    proposal: dict = Field(default_factory=dict, description="结构化 proposal，见设计文档")


# --------------------------------------------------------------------------- #
# 5. Code Assistant（代码辅助）
# --------------------------------------------------------------------------- #
class CodeAssistantInput(BaseModel):
    user_query: str
    paper_ids: list[str] = Field(default_factory=list)
    language: str = "python"


class CodeAssistantOutput(BaseModel):
    status: Status
    code_snippets: list[dict] = Field(default_factory=list, description="[{name, language, code, explanation}]")
    run_instructions: str | None = None


# --------------------------------------------------------------------------- #
# 6. Writer（论文写作）
# --------------------------------------------------------------------------- #
class WriterInput(BaseModel):
    user_query: str


class ClaimEvidence(BaseModel):
    claim: str
    source_chunk_id: str


class WrittenContent(BaseModel):
    section_name: str
    latex_payload: str
    cited_paper_ids: list[str] = Field(default_factory=list)
    claim_evidence_map: list[ClaimEvidence] = Field(default_factory=list)


class WriterOutput(BaseModel):
    status: Status
    written_content: WrittenContent


# --------------------------------------------------------------------------- #
# 7. Critic（论文审查与决策）
# --------------------------------------------------------------------------- #
class CriticInput(BaseModel):
    user_query: str
    paper_latex: str = ""


class CriticInternals(BaseModel):
    target_venue: str | None = None
    checklist: list[str] = Field(default_factory=lambda: ["hallucination_check", "format_check", "novelty_check"])


class Issue(BaseModel):
    type: Literal["Fake Citation", "Format Error", "Logic Gap"]
    location: str
    detail: str
    action_required: str


class VenueMatch(BaseModel):
    name: str
    score: int


class VenueMatchingAnalysis(BaseModel):
    recommended_venues: list[VenueMatch] = Field(default_factory=list)
    match_reason: str


class ReviewReport(BaseModel):
    decision: Literal["ACCEPT", "REJECT_WITH_REVISION"]
    overall_score: float
    sub_scores: dict[str, int] = Field(default_factory=dict)
    issues_found: list[Issue] = Field(default_factory=list)
    venue_matching_analysis: VenueMatchingAnalysis


class CriticOutput(BaseModel):
    status: Status
    review_report: ReviewReport


# --------------------------------------------------------------------------- #
# 全局意图 / 任务规划
# --------------------------------------------------------------------------- #
class Intent(BaseModel):
    task_type: str
    required_agents: list[str]
    description: str


class TaskStep(BaseModel):
    step: int
    agent: str
    action: str


class TaskPlan(BaseModel):
    steps: list[TaskStep] = Field(default_factory=list)


AGENT_OUTPUT = {
    "scout": ScoutOutput,
    "synthesis": SynthesisOutput,
    "librarian": LibrarianOutput,
    "research_design": ResearchDesignOutput,
    "code_assistant": CodeAssistantOutput,
    "writer": WriterOutput,
    "critic": CriticOutput,
}
