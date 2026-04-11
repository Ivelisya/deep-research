from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Callable

from .config import ChatTurn, ResearchProgram, ResearchRun
from .kimi_client import KimiClient


PLAN_MAX_TOKENS = 1400
WEB_RESEARCH_MAX_TOKENS = 4096
CRITIQUE_MAX_TOKENS = 1800
PLAN_PROMPT_CHAR_BUDGET = 900
QUESTION_CHAR_BUDGET = 500
SYSTEM_OVERVIEW_CHAR_BUDGET = 240
RULE_ITEM_CHAR_BUDGET = 110
RULE_ITEM_LIMIT = 6
ANSWER_PROMPT_CHAR_BUDGET = 1200
ANSWER_PROMPT_RETRY_CHAR_BUDGET = 700
CRITIQUE_ANSWER_CHAR_BUDGET = 5000
CRITIQUE_QUESTION_CHAR_BUDGET = 400


def _compact_text(text: str, max_chars: int) -> str:
    normalized_lines = [line.strip() for line in text.replace("\r\n", "\n").splitlines() if line.strip()]
    normalized = "\n".join(normalized_lines).strip()
    if len(normalized) <= max_chars:
        return normalized

    kept_lines: list[str] = []
    remaining_budget = max_chars - len("\n[已为控制上下文长度省略剩余内容]")
    current_size = 0
    for line in normalized_lines:
        line_size = len(line) + (1 if kept_lines else 0)
        if current_size + line_size > remaining_budget:
            break
        kept_lines.append(line)
        current_size += line_size
    compacted = "\n".join(kept_lines).strip()
    if not compacted:
        compacted = normalized[:remaining_budget].strip()
    return f"{compacted}\n[已为控制上下文长度省略剩余内容]"


def _looks_like_context_limit_error(message: str) -> bool:
    normalized = message.lower()
    patterns = (
        "token limit",
        "context length",
        "maximum context",
        "too many tokens",
        "requested:",
    )
    return any(pattern in normalized for pattern in patterns)


def _compact_rule_items(title: str, items: list[str]) -> list[str]:
    limited_items = items[:RULE_ITEM_LIMIT]
    section = [title]
    section.extend(f"- {_compact_text(item, RULE_ITEM_CHAR_BUDGET)}" for item in limited_items)
    if len(items) > RULE_ITEM_LIMIT:
        section.append(f"- [其余 {len(items) - RULE_ITEM_LIMIT} 条规则已省略以控制上下文长度]")
    return section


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
        f"使命：{_compact_text(program.system_overview, SYSTEM_OVERVIEW_CHAR_BUDGET)}",
        *_compact_rule_items("规划规则：", program.planning_rules),
        *_compact_rule_items("搜索规则：", program.search_rules),
        *_compact_rule_items("综合规则：", program.synthesis_rules),
        *_compact_rule_items("回答要求：", program.answer_requirements),
    ]
    return "\n".join(sections)


def build_plan_prompt(program: ResearchProgram, question: str, turns: list[ChatTurn]) -> str:
    history_text = _compact_text(render_history(turns, program.session_window), PLAN_PROMPT_CHAR_BUDGET)
    compacted_question = _compact_text(question, QUESTION_CHAR_BUDGET)
    return (
        "请为下一次回答先生成一份研究简报。\n\n"
        f"会话上下文：\n{history_text}\n\n"
        f"用户问题：\n{compacted_question}\n\n"
        "要求：请尽量使用简洁要点，不要写成长篇报告，总长度尽量控制在 400 字以内。\n\n"
        "输出部分：\n"
        "1. 核心问题\n"
        "2. 子问题\n"
        "3. 需要核验的关键主张\n"
        "4. 相关时间范围\n"
        "5. 建议的回答结构\n"
    )


def build_answer_prompt(
    program: ResearchProgram,
    question: str,
    turns: list[ChatTurn],
    plan: str,
    *,
    compact_mode: bool = False,
) -> str:
    history_text = render_history(turns, program.session_window)
    compacted_history = _compact_text(history_text, ANSWER_PROMPT_CHAR_BUDGET)
    compacted_question = _compact_text(question, QUESTION_CHAR_BUDGET)
    compacted_plan = _compact_text(
        plan,
        ANSWER_PROMPT_RETRY_CHAR_BUDGET if compact_mode else ANSWER_PROMPT_CHAR_BUDGET,
    )
    if compact_mode:
        header = (
            "请以 deep research 对话助手的身份回答用户。\n"
            "当前请求曾触发上下文过长，因此你必须用更精简的方式联网研究与作答。\n"
            "优先回答最关键的问题、保留最重要的日期和来源、避免重复铺垫。\n"
            "直接输出给用户的最终答案。\n\n"
        )
        history_block = "会话上下文（压缩）：\n没有额外历史，聚焦当前问题。\n\n"
    else:
        header = (
            "请以 deep research 对话助手的身份回答用户。\n"
            "当信息具有时效性或存在不确定性时，必须主动联网搜索。\n"
            "重要主张优先采用多来源交叉验证。\n"
            "直接输出给用户的最终答案。\n\n"
        )
        history_block = f"会话上下文：\n{compacted_history}\n\n"

    return (
        header
        + 
        f"{history_block}"
        f"研究简报摘要：\n{compacted_plan}\n\n"
        f"用户问题：\n{compacted_question}\n"
    )


def build_critique_prompt(program: ResearchProgram, question: str, answer: str) -> str:
    rules = "\n".join(f"- {_compact_text(item, RULE_ITEM_CHAR_BUDGET)}" for item in program.critique_rules[:RULE_ITEM_LIMIT])
    compacted_answer = _compact_text(answer, CRITIQUE_ANSWER_CHAR_BUDGET)
    compacted_question = _compact_text(question, CRITIQUE_QUESTION_CHAR_BUDGET)
    return (
        "请严格批判这份答案。\n"
        "重点关注研究质量，而不是只看文风。\n\n"
        f"批判检查清单：\n{rules}\n\n"
        f"问题：\n{compacted_question}\n\n"
        f"答案：\n{compacted_answer}\n"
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
        max_tokens=PLAN_MAX_TOKENS,
    )
    answer_prompt = build_answer_prompt(program, question, history, plan)
    emit("正在进行联网研究...")
    try:
        answer_result = client.web_research(
            system_prompt=system_prompt,
            user_prompt=answer_prompt,
            max_tokens=WEB_RESEARCH_MAX_TOKENS,
        )
    except RuntimeError as exc:
        if not _looks_like_context_limit_error(str(exc)):
            raise
        emit("检测到上下文过长，正在压缩研究简报后重试...")
        answer_prompt = build_answer_prompt(program, question, [], plan, compact_mode=True)
        answer_result = client.web_research(
            system_prompt=system_prompt,
            user_prompt=answer_prompt,
            max_tokens=WEB_RESEARCH_MAX_TOKENS,
        )
        answer_result.trace = [
            *answer_result.trace,
            {
                "runtime_retry": "context_limit_compaction",
                "plan_char_budget": ANSWER_PROMPT_RETRY_CHAR_BUDGET,
                "history_included": False,
            },
        ]
    critique_prompt = build_critique_prompt(program, question, answer_result.content)
    emit("正在审查答案质量...")
    critique = client.text(
        system_prompt=system_prompt,
        user_prompt=critique_prompt,
        max_tokens=CRITIQUE_MAX_TOKENS,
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
