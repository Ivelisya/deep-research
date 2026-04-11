from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Callable

from .config import BenchmarkCase, BenchmarkSummary, CaseReport, CaseScore, ResearchProgram
from .kimi_client import KimiClient
from .runtime import run_research_turn


DATE_RE = re.compile(r"\b(20\d{2}|19\d{2})\b")
URL_RE = re.compile(r"https?://\S+")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
JUDGE_RULES_CHAR_BUDGET = 500
JUDGE_ANSWER_CHAR_BUDGET = 3200
JUDGE_CRITIQUE_CHAR_BUDGET = 1400
JUDGE_TRACE_CHAR_BUDGET = 800
JUDGE_FOCUS_CHAR_BUDGET = 220


def load_benchmark_cases(path: Path) -> list[BenchmarkCase]:
    cases: list[BenchmarkCase] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        cases.append(BenchmarkCase(**json.loads(line)))
    return cases


def _compact_text(text: str, max_chars: int) -> str:
    normalized_lines = [line.strip() for line in text.replace("\r\n", "\n").splitlines() if line.strip()]
    normalized = "\n".join(normalized_lines).strip()
    if len(normalized) <= max_chars:
        return normalized
    suffix = "\n[已为控制评测上下文长度省略剩余内容]"
    budget = max_chars - len(suffix)
    return normalized[: max(0, budget)].rstrip() + suffix


def _summarize_trace(trace: list[dict[str, object]]) -> str:
    summarized_steps: list[dict[str, object]] = []
    for step in trace[:8]:
        if not isinstance(step, dict):
            continue
        summarized_steps.append(
            {
                "backend": step.get("backend"),
                "tool_call_count": len(step.get("tool_calls", [])) if isinstance(step.get("tool_calls"), list) else 0,
                "runtime_retry": step.get("runtime_retry"),
            }
        )
    return _compact_text(json.dumps(summarized_steps, ensure_ascii=False), JUDGE_TRACE_CHAR_BUDGET)


def heuristic_flags(case: BenchmarkCase, answer: str, trace: list[dict[str, object]]) -> list[str]:
    flags: list[str] = []
    tool_calls = sum(len(step.get("tool_calls", [])) for step in trace)
    date_count = len(DATE_RE.findall(answer))
    url_count = len(URL_RE.findall(answer))
    content_units = len(answer.split()) + len(CJK_RE.findall(answer)) * 0.6
    if case.requires_recency and tool_calls == 0:
        flags.append("missing_web_search")
    if case.requires_recency and date_count == 0:
        flags.append("missing_explicit_dates")
    if case.requires_citations and url_count == 0:
        flags.append("missing_clickable_links")
    if content_units < 180:
        flags.append("too_brief")
    return flags


SCORE_FIELDS = [
    "accuracy",
    "completeness",
    "citation_quality",
    "recency_handling",
    "clarity",
    "uncertainty_handling",
    "evidence_coverage",
    "comparative_reasoning",
    "actionability",
]


def judge_case(
    client: KimiClient,
    *,
    program: ResearchProgram,
    case: BenchmarkCase,
    answer: str,
    critique: str,
    trace: list[dict[str, object]],
) -> CaseScore:
    system_prompt = (
        "你是一个严格的 deep research 对话 benchmark 评审器。"
        "你必须评估研究质量，而不是文采或讨好感。"
        "只返回 JSON。"
    )
    compacted_rules = _compact_text(json.dumps(program.benchmark_rules, ensure_ascii=False), JUDGE_RULES_CHAR_BUDGET)
    compacted_answer = _compact_text(answer, JUDGE_ANSWER_CHAR_BUDGET)
    compacted_critique = _compact_text(critique, JUDGE_CRITIQUE_CHAR_BUDGET)
    compacted_focus = _compact_text(case.evaluation_focus, JUDGE_FOCUS_CHAR_BUDGET)
    trace_summary = _summarize_trace(trace)
    user_prompt = (
        "请评估下面这份 benchmark 回答。\n\n"
        f"程序的 benchmark 指导原则：\n{compacted_rules}\n\n"
        f"案例 ID：{case.id}\n"
        f"问题：{case.question}\n"
        f"评估重点：{compacted_focus}\n"
        f"是否要求时效性：{case.requires_recency}\n"
        f"是否要求引用：{case.requires_citations}\n\n"
        f"答案：\n{compacted_answer}\n\n"
        f"自我批判：\n{compacted_critique}\n\n"
        f"工具调用轨迹摘要：\n{trace_summary}\n\n"
        "请返回 JSON，对以下字段按 0-10 分打分："
        "accuracy, completeness, citation_quality, recency_handling, clarity, "
        "uncertainty_handling, evidence_coverage, comparative_reasoning, actionability, "
        "overall_score, short_reason。"
    )
    payload = client.json_object(system_prompt=system_prompt, user_prompt=user_prompt)

    score = CaseScore(
        accuracy=float(payload.get("accuracy", 0.0)),
        completeness=float(payload.get("completeness", 0.0)),
        citation_quality=float(payload.get("citation_quality", 0.0)),
        recency_handling=float(payload.get("recency_handling", 0.0)),
        clarity=float(payload.get("clarity", 0.0)),
        uncertainty_handling=float(payload.get("uncertainty_handling", 0.0)),
        evidence_coverage=float(payload.get("evidence_coverage", 0.0)),
        comparative_reasoning=float(payload.get("comparative_reasoning", 0.0)),
        actionability=float(payload.get("actionability", 0.0)),
        overall_score=float(payload.get("overall_score", 0.0)),
        short_reason=str(payload.get("short_reason", "")),
    )

    flags = heuristic_flags(case, answer, trace)
    if "missing_web_search" in flags:
        score.recency_handling = min(score.recency_handling, 3.0)
        score.citation_quality = min(score.citation_quality, 4.0)
        score.evidence_coverage = min(score.evidence_coverage, 4.0)
    if "missing_explicit_dates" in flags:
        score.recency_handling = min(score.recency_handling, 4.0)
    if "missing_clickable_links" in flags:
        score.citation_quality = min(score.citation_quality, 3.0)
    if "too_brief" in flags:
        score.completeness = min(score.completeness, 5.0)
        score.evidence_coverage = min(score.evidence_coverage, 5.0)
        score.actionability = min(score.actionability, 5.0)

    score.overall_score = round(
        sum(float(getattr(score, field)) for field in SCORE_FIELDS) / len(SCORE_FIELDS),
        4,
    )
    score.heuristic_flags = flags
    return score


def summarize_reports(reports: list[CaseReport]) -> BenchmarkSummary:
    count = len(reports) or 1
    return BenchmarkSummary(
        overall_score=round(sum(item.score.overall_score for item in reports) / count, 4),
        accuracy=round(sum(item.score.accuracy for item in reports) / count, 4),
        completeness=round(sum(item.score.completeness for item in reports) / count, 4),
        citation_quality=round(sum(item.score.citation_quality for item in reports) / count, 4),
        recency_handling=round(sum(item.score.recency_handling for item in reports) / count, 4),
        clarity=round(sum(item.score.clarity for item in reports) / count, 4),
        uncertainty_handling=round(sum(item.score.uncertainty_handling for item in reports) / count, 4),
        evidence_coverage=round(sum(item.score.evidence_coverage for item in reports) / count, 4),
        comparative_reasoning=round(sum(item.score.comparative_reasoning for item in reports) / count, 4),
        actionability=round(sum(item.score.actionability for item in reports) / count, 4),
        case_count=len(reports),
    )


def run_benchmark(
    client: KimiClient,
    *,
    program: ResearchProgram,
    benchmark_path: Path,
    output_dir: Path,
    progress_callback: Callable[[str], None] | None = None,
) -> tuple[BenchmarkSummary, list[CaseReport]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    emit = progress_callback or (lambda _message: None)
    cases = load_benchmark_cases(benchmark_path)
    emit(f"已从 {benchmark_path} 载入 {len(cases)} 个 benchmark 案例。")
    reports: list[CaseReport] = []

    for index, case in enumerate(cases, start=1):
        case_dir = output_dir / f"{index:02d}-{case.id}"
        emit(f"正在运行案例 {index}/{len(cases)}：{case.id}")
        run = run_research_turn(
            client,
            program=program,
            question=case.question,
            turns=[],
            output_dir=case_dir,
            progress_callback=lambda message, case_id=case.id: emit(f"{case_id}: {message}"),
        )
        score = judge_case(
            client,
            program=program,
            case=case,
            answer=run.answer,
            critique=run.critique,
            trace=run.trace,
        )
        report = CaseReport(case=case, run=run, score=score)
        reports.append(report)
        (case_dir / "score.json").write_text(
            json.dumps(score.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (case_dir / "case.json").write_text(
            json.dumps(asdict(case), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    summary = summarize_reports(reports)
    emit(f"Benchmark 完成。overall_score={summary.overall_score:.4f}")
    (output_dir / "summary.json").write_text(
        json.dumps(summary.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "reports.json").write_text(
        json.dumps(
            [
                {
                    "case": asdict(report.case),
                    "score": report.score.to_dict(),
                    "question": report.run.question,
                }
                for report in reports
            ],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return summary, reports
