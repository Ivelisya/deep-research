from __future__ import annotations

import csv
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Callable

from .benchmark import run_benchmark
from .config import BenchmarkSummary, MutationProposal, ResearchProgram
from .git_ops import GitRepo
from .kimi_client import KimiClient
from .program import load_program, save_program


RESULTS_HEADER = ["commit", "overall_score", "citation_quality", "status", "description"]
MUTATION_PROGRAM_CHAR_BUDGET = 2200
MUTATION_RECENT_ROWS_LIMIT = 5


def _compact_text(text: str, max_chars: int) -> str:
    normalized = " ".join(text.replace("\r\n", "\n").split())
    if len(normalized) <= max_chars:
        return normalized
    suffix = " [已为控制实验上下文长度省略剩余内容]"
    budget = max_chars - len(suffix)
    return normalized[: max(0, budget)].rstrip() + suffix


def ensure_results_tsv(path: Path) -> None:
    if path.exists():
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(RESULTS_HEADER)


def append_result(
    path: Path,
    *,
    commit: str,
    summary: BenchmarkSummary,
    status: str,
    description: str,
) -> None:
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(
            [
                commit,
                f"{summary.overall_score:.4f}",
                f"{summary.citation_quality:.4f}",
                status,
                description.replace("\t", " "),
            ]
        )


def read_results(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    normalized_rows: list[dict[str, str]] = []
    for row in rows:
        normalized = dict(row)
        if "citation_quality" not in normalized and "citation_score" in normalized:
            normalized["citation_quality"] = normalized.get("citation_score", "")
        normalized_rows.append(normalized)
    return normalized_rows


def last_keep_commit(path: Path) -> str | None:
    rows = [row for row in read_results(path) if row.get("status") == "keep"]
    if not rows:
        return None
    return rows[-1]["commit"]


def propose_mutation(
    client: KimiClient,
    *,
    program: ResearchProgram,
    summary: BenchmarkSummary,
    recent_rows: list[dict[str, str]],
) -> MutationProposal:
    compact_program = _compact_text(
        json.dumps(program.to_dict(), ensure_ascii=False, separators=(",", ":")),
        MUTATION_PROGRAM_CHAR_BUDGET,
    )
    compact_summary = json.dumps(
        {
            "overall_score": summary.overall_score,
            "accuracy": summary.accuracy,
            "completeness": summary.completeness,
            "citation_quality": summary.citation_quality,
            "recency_handling": summary.recency_handling,
            "uncertainty_handling": summary.uncertainty_handling,
            "evidence_coverage": summary.evidence_coverage,
            "comparative_reasoning": summary.comparative_reasoning,
            "actionability": summary.actionability,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )
    compact_recent_rows = json.dumps(recent_rows[-MUTATION_RECENT_ROWS_LIMIT:], ensure_ascii=False, separators=(",", ":"))
    system_prompt = (
        "你正在为一个 autoresearch 风格的 deep research 对话系统设计下一轮实验。"
        "你只允许修改 program。"
        "请做一个最有可能提升 benchmark 分数的聚焦改动。"
        "保持 program 简洁。"
    )
    user_prompt = (
        "只返回 JSON，字段必须是：description, program。\n\n"
        f"当前 program：\n{compact_program}\n\n"
        f"最新 benchmark 摘要：\n{compact_summary}\n\n"
        f"最近实验结果：\n{compact_recent_rows}\n\n"
        "program 对象必须保持与当前 program 相同的 schema。"
        "本次只能做一个聚焦实验。"
    )
    payload = client.json_object(system_prompt=system_prompt, user_prompt=user_prompt)
    if "program" not in payload:
        raise RuntimeError("变异提案中没有包含 program 对象。")
    return MutationProposal(
        description=str(payload.get("description", "聚焦提示词更新")),
        program=ResearchProgram(**payload["program"]),
    )


def write_mutation_artifact(output_dir: Path, proposal: MutationProposal, base_commit: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "proposal.json").write_text(
        json.dumps(
            {
                "base_commit": base_commit,
                "description": proposal.description,
                "program": asdict(proposal.program),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def empty_summary() -> BenchmarkSummary:
    return BenchmarkSummary(
        overall_score=0.0,
        accuracy=0.0,
        completeness=0.0,
        citation_quality=0.0,
        recency_handling=0.0,
        clarity=0.0,
        uncertainty_handling=0.0,
        evidence_coverage=0.0,
        comparative_reasoning=0.0,
        actionability=0.0,
        case_count=0,
    )


def run_autoresearch_loop(
    client: KimiClient,
    *,
    repo_root: Path,
    program_path: Path,
    benchmark_path: Path,
    artifacts_root: Path,
    results_path: Path,
    rounds: int | None,
    forever: bool,
    push_on_keep: bool,
    progress_callback: Callable[[str], None] | None = None,
) -> BenchmarkSummary:
    emit = progress_callback or (lambda _message: None)
    repo = GitRepo(repo_root)
    if not repo.is_repo():
        raise RuntimeError("当前目录不是 git 仓库。请先运行 setup 命令。")
    if not repo.has_commits():
        raise RuntimeError("当前 git 仓库还没有提交记录。请先运行 setup 命令。")
    repo.ensure_clean_tracked_files()

    ensure_results_tsv(results_path)
    current_program = load_program(program_path)
    baseline_dir = artifacts_root / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-baseline"
    emit("正在运行 baseline benchmark...")
    best_summary, _ = run_benchmark(
        client,
        program=current_program,
        benchmark_path=benchmark_path,
        output_dir=baseline_dir,
        progress_callback=lambda message: emit(f"baseline: {message}"),
    )
    current_commit = repo.current_commit(short=True)
    existing_rows = read_results(results_path)
    if not any(row["commit"] == current_commit for row in existing_rows):
        append_result(
            results_path,
            commit=current_commit,
            summary=best_summary,
            status="keep",
            description="baseline",
        )

    iteration = 0
    while forever or (rounds is not None and iteration < rounds):
        iteration += 1
        base_commit = repo.current_commit(short=True)
        emit(f"正在从 commit {base_commit} 开始第 {iteration} 轮。")
        current_program = load_program(program_path)
        recent_rows = read_results(results_path)
        proposal = propose_mutation(
            client,
            program=current_program,
            summary=best_summary,
            recent_rows=recent_rows,
        )
        emit(f"本轮提议改动：{proposal.description}")

        round_tag = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-round-{iteration:04d}"
        round_dir = artifacts_root / round_tag
        write_mutation_artifact(round_dir, proposal, base_commit)
        save_program(proposal.program, program_path)
        candidate_commit = repo.commit_paths(["program.md"], f"experiment: {proposal.description}")
        emit(f"已创建候选 commit {candidate_commit}，正在运行 benchmark...")

        try:
            summary, _ = run_benchmark(
                client,
                program=proposal.program,
                benchmark_path=benchmark_path,
                output_dir=round_dir / "benchmark",
                progress_callback=lambda message, round_number=iteration: emit(f"round {round_number}: {message}"),
            )
        except KeyboardInterrupt:
            repo.reset_hard(base_commit)
            emit(f"第 {iteration} 轮被手动中断，已回滚到 {base_commit}。")
            raise
        except Exception:
            repo.reset_hard(base_commit)
            append_result(
                results_path,
                commit=candidate_commit,
                summary=empty_summary(),
                status="crash",
                description=proposal.description,
            )
            emit(f"第 {iteration} 轮发生崩溃，已回滚到 {base_commit}。")
            continue

        if summary.overall_score > best_summary.overall_score:
            best_summary = summary
            append_result(
                results_path,
                commit=candidate_commit,
                summary=summary,
                status="keep",
                description=proposal.description,
            )
            emit(
                f"第 {iteration} 轮已保留。score={summary.overall_score:.4f} "
                f"(当前最佳={best_summary.overall_score:.4f})"
            )
            if push_on_keep:
                if not repo.has_remote():
                    raise RuntimeError("启用了 push_on_keep，但当前不存在名为 origin 的 git remote。")
                repo.push_current()
                emit("已将保留版本推送到 origin。")
        else:
            append_result(
                results_path,
                commit=candidate_commit,
                summary=summary,
                status="discard",
                description=proposal.description,
            )
            repo.reset_hard(base_commit)
            emit(
                f"第 {iteration} 轮已丢弃。score={summary.overall_score:.4f} "
                f"(当前最佳={best_summary.overall_score:.4f})。已回滚到 {base_commit}。"
            )

    return best_summary
