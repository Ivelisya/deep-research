from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Callable

from .config import ChatTurn, ResearchProgram, ResearchRun
from .kimi_client import KimiClient


def render_history(turns: list[ChatTurn], window: int) -> str:
    recent_turns = turns[-window:] if window > 0 else turns
    if not recent_turns:
        return "No prior conversation context."
    lines = []
    for turn in recent_turns:
        lines.append(f"{turn.role.upper()}: {turn.content}")
    return "\n\n".join(lines)


def build_system_prompt(program: ResearchProgram) -> str:
    sections = [
        f"Mission: {program.system_overview}",
        "Planning Rules:",
        *[f"- {item}" for item in program.planning_rules],
        "Search Rules:",
        *[f"- {item}" for item in program.search_rules],
        "Synthesis Rules:",
        *[f"- {item}" for item in program.synthesis_rules],
        "Answer Requirements:",
        *[f"- {item}" for item in program.answer_requirements],
    ]
    return "\n".join(sections)


def build_plan_prompt(program: ResearchProgram, question: str, turns: list[ChatTurn]) -> str:
    return (
        "Create a research brief for the next answer.\n\n"
        f"Conversation context:\n{render_history(turns, program.session_window)}\n\n"
        f"User question:\n{question}\n\n"
        "Output sections:\n"
        "1. Core question\n"
        "2. Sub-questions\n"
        "3. Claims that require verification\n"
        "4. Time range that matters\n"
        "5. Proposed answer structure\n"
    )


def build_answer_prompt(program: ResearchProgram, question: str, turns: list[ChatTurn], plan: str) -> str:
    return (
        "Answer the user as a deep research chat assistant.\n"
        "Use web search whenever current or uncertain information matters.\n"
        "Prefer multiple sources when the claim is important.\n"
        "Write the final answer directly for the user.\n\n"
        f"Conversation context:\n{render_history(turns, program.session_window)}\n\n"
        f"Research brief:\n{plan}\n\n"
        f"User question:\n{question}\n"
    )


def build_critique_prompt(program: ResearchProgram, question: str, answer: str) -> str:
    rules = "\n".join(f"- {item}" for item in program.critique_rules)
    return (
        "Critique the answer strictly.\n"
        "Focus on research quality, not style alone.\n\n"
        f"Critique checklist:\n{rules}\n\n"
        f"Question:\n{question}\n\n"
        f"Answer:\n{answer}\n"
    )


def run_research_turn(
    client: KimiClient,
    *,
    program: ResearchProgram,
    question: str,
    turns: list[ChatTurn] | None = None,
    output_dir: Path | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> ResearchRun:
    history = turns or []
    emit = progress_callback or (lambda _message: None)
    system_prompt = build_system_prompt(program)
    plan_prompt = build_plan_prompt(program, question, history)
    emit("Planning research brief...")
    plan = client.text(
        system_prompt=system_prompt,
        user_prompt=plan_prompt,
        max_tokens=2400,
    )
    answer_prompt = build_answer_prompt(program, question, history, plan)
    emit("Running web research...")
    answer_result = client.web_research(
        system_prompt=system_prompt,
        user_prompt=answer_prompt,
        max_tokens=8192,
    )
    critique_prompt = build_critique_prompt(program, question, answer_result.content)
    emit("Reviewing answer quality...")
    critique = client.text(
        system_prompt=system_prompt,
        user_prompt=critique_prompt,
        max_tokens=2400,
    )
    run = ResearchRun(
        question=question,
        plan=plan,
        answer=answer_result.content,
        critique=critique,
        usage=answer_result.usage,
        trace=answer_result.trace,
        prompts={
            "system_prompt": system_prompt,
            "plan_prompt": plan_prompt,
            "answer_prompt": answer_prompt,
            "critique_prompt": critique_prompt,
        },
    )
    if output_dir is not None:
        emit(f"Saving artifacts to {output_dir}...")
        save_research_run(run, output_dir)
    emit("Finished.")
    return run


def save_research_run(run: ResearchRun, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "plan.md").write_text(run.plan, encoding="utf-8")
    (output_dir / "answer.md").write_text(run.answer, encoding="utf-8")
    (output_dir / "critique.md").write_text(run.critique, encoding="utf-8")
    if run.prompts:
        prompts_dir = output_dir / "prompts"
        prompts_dir.mkdir(parents=True, exist_ok=True)
        for name, content in run.prompts.items():
            (prompts_dir / f"{name}.md").write_text(content, encoding="utf-8")
    (output_dir / "trace.json").write_text(
        json.dumps(run.trace, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "usage.json").write_text(
        json.dumps(run.usage, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "run.json").write_text(
        json.dumps(asdict(run), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_session(path: Path) -> list[ChatTurn]:
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [ChatTurn(**item) for item in payload]


def save_session(path: Path, turns: list[ChatTurn]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([asdict(turn) for turn in turns], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
