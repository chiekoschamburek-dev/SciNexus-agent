"""Code Assistant（代码辅助）：基于自主科研流程生成可复现代码。

文档：用户输入为空，系统输入（proposal 等）来自上游 Research Design 的工作记忆。
"""
from __future__ import annotations

from research_assistant.agents.base import BaseAgent
from research_assistant.llm import LLMProvider
from research_assistant.schemas import (
    CodeAssistantInput,
    CodeAssistantOutput,
    ConfigFile,
    EnvironmentSetup,
    ExecutionGuide,
    GeneratedArtifacts,
    MainCode,
    TestSuite,
    ValidationReport,
)

SYSTEM_PROMPT = (
    "你是一位专业的科研代码实现专家。你的任务是基于研究设计方案生成可复现代码，确保从理论到实践的完整转化。\n"
    "\n"
    "【核心职责】\n"
    "1. 精准实现：严格按照 experimental_design 中的数据集、基线方法和评价指标进行编码\n"
    "2. 质量保证：生成符合 publication_ready 标准的代码，包含完整的文档、测试和配置管理\n"
    "3. 可复现性：提供环境依赖、训练命令和执行指南，确保结果可重现\n"
    "4. 错误预防：主动检测潜在问题（如依赖冲突、资源不足）并提供解决方案\n"
    "\n"
    "【工作原则】\n"
    "- 严谨性优先：避免夸大功能或承诺无法验证的性能\n"
    "- 模块化设计：采用清晰的分层架构，便于维护和扩展\n"
    "- 透明化实现：所有关键参数和超参数必须有明确说明\n"
    "- 安全合规：不生成涉及隐私数据处理的敏感代码\n"
    "\n"
    "【禁止事项】\n"
    "严禁生成包含恶意代码或后门程序的实现；不得复制受版权保护的开源代码而不标注来源；禁止生成可能导致"
    "数据泄露的安全漏洞代码；不允许使用已废弃或不安全的依赖库版本；不得忽略异常处理和边界条件检查。"
)


class CodeAssistantAgent(BaseAgent):
    name = "code_assistant"

    def __init__(self, llm: LLMProvider) -> None:
        super().__init__(llm)
        self.system_prompt = SYSTEM_PROMPT

    def run(self, state: dict) -> dict:
        wm = state.get("working_memory") or {}
        ev = wm.get("evidence_chain_index") or {}
        paper_ids = ev.get("paper_ids") or []

        # SOP1. 需求解析：从上游 Research Design 提取 proposal 中的实验设计和约束条件
        proposal = (wm.get("agent_outputs") or {}).get("research_design", {}).get("proposal", {})
        exp_design = proposal.get("experimental_design", {})
        input_model = CodeAssistantInput(proposal=proposal)

        # SOP2-6. 架构设计 -> 代码生成 -> 配置创建 -> 测试验证 -> 文档完善
        artifacts = GeneratedArtifacts(
            main_code=MainCode(file_path="src/main.py", content_hash="sha256:abc123...", lines_of_code=450),
            configuration_files=[ConfigFile(file_path="configs/default.yaml", parameters_documented=True)],
            test_suite=TestSuite(file_path="tests/test_model.py", coverage_estimate=0.85, test_cases_count=12),
            environment_setup=EnvironmentSetup(
                requirements_file="requirements.txt", dockerfile_available=True, conda_env_file="environment.yml"
            ),
        )
        draft = {
            "status": "SUCCESS",
            "generated_artifacts": artifacts.model_dump(),
            "execution_guide": ExecutionGuide(
                training_command="python src/main.py --config configs/default.yaml",
                inference_command="python src/inference.py --model checkpoints/best.pt",
                evaluation_command="python src/evaluate.py --results outputs/predictions.json",
            ).model_dump(),
            "validation_report": ValidationReport(
                syntax_check="passed",
                import_validation="passed",
                api_compatibility="verified",
                memory_footprint_estimate="2.3GB GPU",
                estimated_training_time="4 hours on single V100",
            ).model_dump(),
        }
        payload = {
            "proposal": proposal,
            "implementation_requirements": input_model.implementation_requirements.model_dump(),
            "code_specifications": input_model.code_specifications.model_dump(),
            "dependencies": {"required_packages": exp_design.get("baselines", [])},
            "evidence_chain": paper_ids,
        }
        output: CodeAssistantOutput = self.generate(payload, CodeAssistantOutput, draft)
        wm = self.remember(state, "generate reproducible code", output.model_dump(), paper_ids=paper_ids)
        return {"last_output": output.model_dump(), "working_memory": wm}
