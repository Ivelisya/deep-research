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
        "# Deep Research Program\n\n"
        "This file is the editable strategy file for the autoresearch loop.\n\n"
        "- The runtime code stays fixed.\n"
        "- The experiment loop edits this file only.\n"
        "- Benchmark scores decide whether a change is kept or discarded.\n\n"
        "```json\n"
        f"{pretty_json}\n"
        "```\n"
    )


def save_program(program: ResearchProgram, path: Path) -> None:
    path.write_text(render_program_markdown(program), encoding="utf-8")
