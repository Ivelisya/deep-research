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


RESULTS_HEADER = ["commit", "overall_score", "citation_score", "status", "description"]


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
        return list(csv.DictReader(handle, delimiter="\t"))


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
    system_prompt = (
        "You are designing the next experiment for an autoresearch-style deep research chat. "
        "You may edit the program only. "
        "Make one focused change that is likely to improve benchmark score. "
        "Keep the program concise."
    )
    user_prompt = (
        "Return JSON only with keys: description, program.\n\n"
        f"Current program:\n{json.dumps(program.to_dict(), ensure_ascii=False, indent=2)}\n\n"
        f"Latest benchmark summary:\n{json.dumps(summary.to_dict(), ensure_ascii=False, indent=2)}\n\n"
        f"Recent results:\n{json.dumps(recent_rows[-8:], ensure_ascii=False, indent=2)}\n\n"
        "The program object must preserve the same schema as the current program. "
        "Make exactly one focused experiment."
    )
    payload = client.json_object(system_prompt=system_prompt, user_prompt=user_prompt)
    if "program" not in payload:
        raise RuntimeError("Mutation proposal did not include a program object.")
    return MutationProposal(
        description=str(payload.get("description", "focused prompt update")),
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
        raise RuntimeError("Not a git repository. Run the setup command first.")
    if not repo.has_commits():
        raise RuntimeError("Git repository has no commits yet. Run the setup command first.")
    repo.ensure_clean_tracked_files()

    ensure_results_tsv(results_path)
    current_program = load_program(program_path)
    baseline_dir = artifacts_root / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-baseline"
    emit("Running baseline benchmark...")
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
        emit(f"Starting round {iteration} from commit {base_commit}.")
        current_program = load_program(program_path)
        recent_rows = read_results(results_path)
        proposal = propose_mutation(
            client,
            program=current_program,
            summary=best_summary,
            recent_rows=recent_rows,
        )
        emit(f"Proposed mutation: {proposal.description}")

        round_tag = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-round-{iteration:04d}"
        round_dir = artifacts_root / round_tag
        write_mutation_artifact(round_dir, proposal, base_commit)
        save_program(proposal.program, program_path)
        candidate_commit = repo.commit_paths(["program.md"], f"experiment: {proposal.description}")
        emit(f"Created candidate commit {candidate_commit}. Running benchmark...")

        try:
            summary, _ = run_benchmark(
                client,
                program=proposal.program,
                benchmark_path=benchmark_path,
                output_dir=round_dir / "benchmark",
                progress_callback=lambda message, round_number=iteration: emit(f"round {round_number}: {message}"),
            )
        except Exception:
            repo.reset_hard(base_commit)
            append_result(
                results_path,
                commit=candidate_commit,
                summary=empty_summary(),
                status="crash",
                description=proposal.description,
            )
            emit(f"Round {iteration} crashed. Reset back to {base_commit}.")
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
                f"Round {iteration} kept. score={summary.overall_score:.4f} "
                f"(best={best_summary.overall_score:.4f})"
            )
            if push_on_keep:
                if not repo.has_remote():
                    raise RuntimeError("push_on_keep requested, but no git remote named origin exists.")
                repo.push_current()
                emit("Pushed kept commit to origin.")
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
                f"Round {iteration} discarded. score={summary.overall_score:.4f} "
                f"(best={best_summary.overall_score:.4f}). Reset back to {base_commit}."
            )

    return best_summary
