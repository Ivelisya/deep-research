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


def load_benchmark_cases(path: Path) -> list[BenchmarkCase]:
    cases: list[BenchmarkCase] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        cases.append(BenchmarkCase(**json.loads(line)))
    return cases


def heuristic_flags(case: BenchmarkCase, answer: str, trace: list[dict[str, object]]) -> list[str]:
    flags: list[str] = []
    tool_calls = sum(len(step.get("tool_calls", [])) for step in trace)
    date_count = len(DATE_RE.findall(answer))
    url_count = len(URL_RE.findall(answer))
    if case.requires_recency and tool_calls == 0:
        flags.append("missing_web_search")
    if case.requires_recency and date_count == 0:
        flags.append("missing_explicit_dates")
    if case.requires_citations and url_count == 0:
        flags.append("missing_clickable_links")
    if len(answer.split()) < 180:
        flags.append("too_brief")
    return flags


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
        "You are a strict evaluator for a deep research chat benchmark. "
        "You must score research quality, not charm. "
        "Return JSON only."
    )
    user_prompt = (
        "Evaluate the following benchmark answer.\n\n"
        f"Program benchmark guidance:\n{json.dumps(program.benchmark_rules, ensure_ascii=False)}\n\n"
        f"Case id: {case.id}\n"
        f"Question: {case.question}\n"
        f"Evaluation focus: {case.evaluation_focus}\n"
        f"Requires recency: {case.requires_recency}\n"
        f"Requires citations: {case.requires_citations}\n\n"
        f"Answer:\n{answer}\n\n"
        f"Self critique:\n{critique}\n\n"
        f"Tool trace summary:\n{json.dumps(trace, ensure_ascii=False)}\n\n"
        "Return JSON with keys: "
        "accuracy, completeness, citation_quality, recency_handling, clarity, "
        "uncertainty_handling, overall_score, short_reason."
    )
    payload = client.json_object(system_prompt=system_prompt, user_prompt=user_prompt)

    score = CaseScore(
        accuracy=float(payload.get("accuracy", 0.0)),
        completeness=float(payload.get("completeness", 0.0)),
        citation_quality=float(payload.get("citation_quality", 0.0)),
        recency_handling=float(payload.get("recency_handling", 0.0)),
        clarity=float(payload.get("clarity", 0.0)),
        uncertainty_handling=float(payload.get("uncertainty_handling", 0.0)),
        overall_score=float(payload.get("overall_score", 0.0)),
        short_reason=str(payload.get("short_reason", "")),
    )

    flags = heuristic_flags(case, answer, trace)
    if "missing_web_search" in flags:
        score.recency_handling = min(score.recency_handling, 3.0)
        score.citation_quality = min(score.citation_quality, 4.0)
    if "missing_explicit_dates" in flags:
        score.recency_handling = min(score.recency_handling, 4.0)
    if "missing_clickable_links" in flags:
        score.citation_quality = min(score.citation_quality, 3.0)
    if "too_brief" in flags:
        score.completeness = min(score.completeness, 5.0)

    score.overall_score = round(
        (
            score.accuracy
            + score.completeness
            + score.citation_quality
            + score.recency_handling
            + score.clarity
            + score.uncertainty_handling
        )
        / 6.0,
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
    emit(f"Loaded {len(cases)} benchmark cases from {benchmark_path}.")
    reports: list[CaseReport] = []

    for index, case in enumerate(cases, start=1):
        case_dir = output_dir / f"{index:02d}-{case.id}"
        emit(f"Running case {index}/{len(cases)}: {case.id}")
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
    emit(f"Benchmark finished. overall_score={summary.overall_score:.4f}")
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
