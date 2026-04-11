from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ResearchProgram:
    name: str = "baseline"
    system_overview: str = (
        "你是一个自治的 deep research 对话智能体。"
        "你会先规划，再搜索、比较，最后谨慎作答。"
    )
    planning_rules: list[str] = field(default_factory=list)
    search_rules: list[str] = field(default_factory=list)
    synthesis_rules: list[str] = field(default_factory=list)
    answer_requirements: list[str] = field(default_factory=list)
    critique_rules: list[str] = field(default_factory=list)
    mutation_rules: list[str] = field(default_factory=list)
    benchmark_rules: list[str] = field(default_factory=list)
    session_window: int = 8

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BenchmarkCase:
    id: str
    question: str
    evaluation_focus: str
    requires_recency: bool = True
    requires_citations: bool = True


@dataclass
class ChatTurn:
    role: str
    content: str


@dataclass
class ResearchRun:
    question: str
    plan: str
    answer: str
    critique: str
    usage: dict[str, Any]
    trace: list[dict[str, Any]]
    prompts: dict[str, str] = field(default_factory=dict)


@dataclass
class CaseScore:
    accuracy: float
    completeness: float
    citation_quality: float
    recency_handling: float
    clarity: float
    uncertainty_handling: float
    evidence_coverage: float
    comparative_reasoning: float
    actionability: float
    overall_score: float
    short_reason: str
    heuristic_flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CaseReport:
    case: BenchmarkCase
    run: ResearchRun
    score: CaseScore


@dataclass
class BenchmarkSummary:
    overall_score: float
    accuracy: float
    completeness: float
    citation_quality: float
    recency_handling: float
    clarity: float
    uncertainty_handling: float
    evidence_coverage: float
    comparative_reasoning: float
    actionability: float
    case_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MutationProposal:
    description: str
    program: ResearchProgram
