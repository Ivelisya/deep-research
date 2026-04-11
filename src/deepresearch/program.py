from __future__ import annotations

import json
import re
from pathlib import Path

from .config import ResearchProgram


JSON_BLOCK_RE = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)


def load_program(path: Path) -> ResearchProgram:
    text = path.read_text(encoding="utf-8")
    match = JSON_BLOCK_RE.search(text)
    if not match:
        raise RuntimeError(f"Could not find a JSON block in {path}.")
    payload = json.loads(match.group(1))
    return ResearchProgram(**payload)


def render_program_markdown(program: ResearchProgram) -> str:
    pretty_json = json.dumps(program.to_dict(), ensure_ascii=False, indent=2)
    return (
        "# Deep Research 策略文件\n\n"
        "这个文件是 `autoresearch` 循环中唯一会被持续优化的策略文件。\n\n"
        "- 运行时代码保持固定\n"
        "- 实验循环只修改这个文件\n"
        "- benchmark 分数决定改动是保留还是回滚\n\n"
        "```json\n"
        f"{pretty_json}\n"
        "```\n"
    )


def save_program(program: ResearchProgram, path: Path) -> None:
    path.write_text(render_program_markdown(program), encoding="utf-8")
