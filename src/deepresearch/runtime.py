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
        return "没有历史会话上下文。"
    lines = []
    for turn in recent_turns:
        role_map = {"user": "用户", "assistant": "助手", "system": "系统"}
        label = role_map.get(turn.role.lower(), turn.role.upper())
        lines.append(f"{label}: {turn.content}")
    return "\n\n".join(lines)


def build_system_prompt(program: ResearchProgram) -> str:
    sections = [
        f"使命：{program.system_overview}",
        "规划规则：",
        *[f"- {item}" for item in program.planning_rules],
        "搜索规则：",
        *[f"- {item}" for item in program.search_rules],
        "综合规则：",
        *[f"- {item}" for item in program.synthesis_rules],
        "回答要求：",
        *[f"- {item}" for item in program.answer_requirements],
    ]
    return "\n".join(sections)


def build_plan_prompt(program: ResearchProgram, question: str, turns: list[ChatTurn]) -> str:
    return (
        "请为下一次回答先生成一份研究简报。\n\n"
        f"会话上下文：\n{render_history(turns, program.session_window)}\n\n"
        f"用户问题：\n{question}\n\n"
        "输出部分：\n"
        "1. 核心问题\n"
        "2. 子问题\n"
        "3. 需要核验的关键主张\n"
        "4. 相关时间范围\n"
        "5. 建议的回答结构\n"
    )


def build_answer_prompt(program: ResearchProgram, question: str, turns: list[ChatTurn], plan: str) -> str:
    return (
        "请以 deep research 对话助手的身份回答用户。\n"
        "当信息具有时效性或存在不确定性时，必须主动联网搜索。\n"
        "重要主张优先采用多来源交叉验证。\n"
        "直接输出给用户的最终答案。\n\n"
        f"会话上下文：\n{render_history(turns, program.session_window)}\n\n"
        f"研究简报：\n{plan}\n\n"
        f"用户问题：\n{question}\n"
    )


def build_critique_prompt(program: ResearchProgram, question: str, answer: str) -> str:
    rules = "\n".join(f"- {item}" for item in program.critique_rules)
    return (
        "请严格批判这份答案。\n"
        "重点关注研究质量，而不是只看文风。\n\n"
        f"批判检查清单：\n{rules}\n\n"
        f"问题：\n{question}\n\n"
        f"答案：\n{answer}\n"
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
    emit("正在生成研究简报...")
    plan = client.text(
        system_prompt=system_prompt,
        user_prompt=plan_prompt,
        max_tokens=2400,
    )
    answer_prompt = build_answer_prompt(program, question, history, plan)
    emit("正在进行联网研究...")
    answer_result = client.web_research(
        system_prompt=system_prompt,
        user_prompt=answer_prompt,
        max_tokens=8192,
    )
    critique_prompt = build_critique_prompt(program, question, answer_result.content)
    emit("正在审查答案质量...")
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
        emit(f"正在保存产物到 {output_dir} ...")
        save_research_run(run, output_dir)
    emit("已完成。")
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
