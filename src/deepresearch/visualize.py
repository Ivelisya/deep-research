from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from .benchmark import load_benchmark_cases
from .git_ops import GitRepo
from .kimi_client import resolve_runtime_config
from .loop import read_results


def _safe_float(value: object) -> float | None:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _load_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def _fmt_delta(current: float | None, previous: float | None) -> str:
    if current is None or previous is None:
        return "-"
    delta = current - previous
    return f"{delta:+.4f}"


def _status_class(status: str) -> str:
    return {
        "keep": "status-keep",
        "discard": "status-discard",
        "crash": "status-crash",
    }.get(status, "status-other")


def _score_history_svg(rows: list[dict[str, str]]) -> str:
    points = [_safe_float(row.get("overall_score")) for row in rows]
    values = [value for value in points if value is not None]
    if not values:
        return '<div class="empty-state">No experiment results yet. Run <code>iterate --rounds 1</code> to populate the history.</div>'

    width = 980
    height = 320
    padding_left = 56
    padding_right = 24
    padding_top = 24
    padding_bottom = 42
    inner_width = width - padding_left - padding_right
    inner_height = height - padding_top - padding_bottom
    min_value = min(values)
    max_value = max(values)
    if max_value == min_value:
        max_value += 1.0

    def x_for(index: int) -> float:
        if len(values) == 1:
            return padding_left + inner_width / 2
        return padding_left + inner_width * index / (len(values) - 1)

    def y_for(value: float) -> float:
        ratio = (value - min_value) / (max_value - min_value)
        return padding_top + inner_height * (1 - ratio)

    polyline = " ".join(f"{x_for(index):.1f},{y_for(value):.1f}" for index, value in enumerate(values))
    circles = []
    for index, row in enumerate(rows):
        value = _safe_float(row.get("overall_score"))
        if value is None:
            continue
        circles.append(
            f'<circle class="{_status_class(row.get("status", ""))}" cx="{x_for(index):.1f}" cy="{y_for(value):.1f}" r="4.5" />'
        )

    grid_lines = []
    axis_labels = []
    for step in range(5):
        ratio = step / 4
        y = padding_top + inner_height * ratio
        label_value = max_value - (max_value - min_value) * ratio
        grid_lines.append(
            f'<line x1="{padding_left}" y1="{y:.1f}" x2="{width - padding_right}" y2="{y:.1f}" />'
        )
        axis_labels.append(f'<text x="10" y="{y + 4:.1f}">{label_value:.2f}</text>')

    x_labels = []
    for index in range(len(values)):
        if len(values) > 14 and index not in {0, len(values) - 1} and index % 3 != 0:
            continue
        x = x_for(index)
        x_labels.append(f'<text x="{x:.1f}" y="{height - 10}">#{index + 1}</text>')

    return f"""
<svg viewBox="0 0 {width} {height}" class="score-chart" role="img" aria-label="Overall score history">
  <g class="chart-grid">
    {''.join(grid_lines)}
  </g>
  <g class="chart-axis">
    {''.join(axis_labels)}
    {''.join(x_labels)}
  </g>
  <polyline class="chart-line" points="{polyline}" />
  <g class="chart-points">
    {''.join(circles)}
  </g>
</svg>
"""


def _case_score_bars(reports: list[dict[str, Any]]) -> str:
    if not reports:
        return '<div class="empty-state">No case-level scores available yet.</div>'

    bars = []
    for report in reports:
        case = report.get("case", {})
        score = report.get("score", {})
        overall = _safe_float(score.get("overall_score")) or 0.0
        width_pct = max(0.0, min(100.0, overall * 10.0))
        bars.append(
            f"""
            <article class="case-bar-card">
              <div class="case-bar-head">
                <div class="case-id">{html.escape(str(case.get('id', '-')))}</div>
                <div class="case-score">{overall:.2f}</div>
              </div>
              <div class="case-bar-track">
                <div class="case-bar-fill" style="width: {width_pct:.1f}%;"></div>
              </div>
              <div class="case-bar-reason">{html.escape(str(score.get('short_reason', '')))}</div>
            </article>
            """
        )
    return "\n".join(bars)


def _collect_benchmark_runs(artifacts_dir: Path) -> list[dict[str, Any]]:
    if not artifacts_dir.exists():
        return []

    runs: list[dict[str, Any]] = []
    for summary_path in artifacts_dir.rglob("summary.json"):
        summary = _load_json(summary_path)
        if not isinstance(summary, dict):
            continue
        score = _safe_float(summary.get("overall_score"))
        if score is None:
            continue
        reports = _load_json(summary_path.parent / "reports.json")
        runs.append(
            {
                "name": str(summary_path.parent.relative_to(artifacts_dir)),
                "summary": summary,
                "reports": reports if isinstance(reports, list) else [],
                "updated_at": datetime.fromtimestamp(summary_path.stat().st_mtime),
            }
        )
    runs.sort(key=lambda item: item["updated_at"], reverse=True)
    return runs


def _collect_proposals(artifacts_dir: Path) -> list[dict[str, Any]]:
    if not artifacts_dir.exists():
        return []

    proposals: list[dict[str, Any]] = []
    for proposal_path in artifacts_dir.rglob("proposal.json"):
        payload = _load_json(proposal_path)
        if not isinstance(payload, dict):
            continue
        proposals.append(
            {
                "name": str(proposal_path.parent.relative_to(artifacts_dir)),
                "payload": payload,
                "updated_at": datetime.fromtimestamp(proposal_path.stat().st_mtime),
            }
        )
    proposals.sort(key=lambda item: item["updated_at"], reverse=True)
    return proposals


def _collect_prompt_runs(artifacts_dir: Path) -> list[dict[str, Any]]:
    if not artifacts_dir.exists():
        return []

    runs: list[dict[str, Any]] = []
    for prompts_dir in artifacts_dir.rglob("prompts"):
        if not prompts_dir.is_dir():
            continue
        prompt_files = {file.stem: _read_text(file) for file in prompts_dir.glob("*.md")}
        if not prompt_files:
            continue
        parent = prompts_dir.parent
        runs.append(
            {
                "name": str(parent.relative_to(artifacts_dir)),
                "prompts": prompt_files,
                "answer": _read_text(parent / "answer.md"),
                "plan": _read_text(parent / "plan.md"),
                "critique": _read_text(parent / "critique.md"),
                "updated_at": datetime.fromtimestamp(prompts_dir.stat().st_mtime),
            }
        )
    runs.sort(key=lambda item: item["updated_at"], reverse=True)
    return runs


def _collect_sessions(sessions_dir: Path) -> list[dict[str, Any]]:
    if not sessions_dir.exists():
        return []

    sessions: list[dict[str, Any]] = []
    for session_path in sessions_dir.glob("*.json"):
        payload = _load_json(session_path)
        if not isinstance(payload, list):
            continue
        sessions.append(
            {
                "name": session_path.stem,
                "turns": payload,
                "updated_at": datetime.fromtimestamp(session_path.stat().st_mtime),
            }
        )
    sessions.sort(key=lambda item: item["updated_at"], reverse=True)
    return sessions


def _render_session_preview(session: dict[str, Any] | None) -> str:
    if not session:
        return '<div class="empty-state">No saved session history yet.</div>'

    turns = session.get("turns", [])
    cards = []
    for turn in turns[-6:]:
        role = str(turn.get("role", "unknown"))
        content = str(turn.get("content", ""))
        cards.append(
            f"""
            <article class="turn-card {html.escape(role)}">
              <div class="turn-role">{html.escape(role.upper())}</div>
              <div class="turn-content">{html.escape(content[:800])}</div>
            </article>
            """
        )
    return "\n".join(cards)


def _render_program_snapshot(program_path: Path) -> str:
    text = _read_text(program_path).strip()
    if not text:
        return '<div class="empty-state">program.md not found.</div>'
    return f"<pre>{html.escape(text)}</pre>"


def _render_prompt_bundle(prompt_run: dict[str, Any] | None) -> str:
    if not prompt_run:
        return '<div class="empty-state">No prompt bundle captured yet. Run <code>chat</code> or <code>benchmark</code> after the latest changes.</div>'

    sections = []
    prompts = prompt_run.get("prompts", {})
    order = ["system_prompt", "plan_prompt", "answer_prompt", "critique_prompt"]
    for key in order:
        content = str(prompts.get(key, "")).strip()
        if not content:
            continue
        sections.append(
            f"""
            <details class="prompt-block">
              <summary>{html.escape(key)}</summary>
              <pre>{html.escape(content)}</pre>
            </details>
            """
        )
    if not sections:
        return '<div class="empty-state">Prompt files were not found in the latest run.</div>'
    return "\n".join(sections)


def build_dashboard(
    *,
    repo_root: Path,
    benchmark_path: Path,
    results_path: Path,
    artifacts_dir: Path,
    output_path: Path,
    program_path: Path | None = None,
    sessions_dir: Path | None = None,
) -> Path:
    repo = GitRepo(repo_root)
    runtime = resolve_runtime_config()
    rows = read_results(results_path)
    cases = load_benchmark_cases(benchmark_path)
    benchmark_runs = _collect_benchmark_runs(artifacts_dir)
    proposals = _collect_proposals(artifacts_dir)
    prompt_runs = _collect_prompt_runs(artifacts_dir)
    sessions = _collect_sessions(sessions_dir or repo_root / "sessions")
    current_program_path = program_path or repo_root / "program.md"

    latest_run = benchmark_runs[0] if benchmark_runs else None
    previous_run = benchmark_runs[1] if len(benchmark_runs) > 1 else None
    latest_run_score = _safe_float(latest_run["summary"].get("overall_score")) if latest_run else None
    previous_run_score = _safe_float(previous_run["summary"].get("overall_score")) if previous_run else None

    keep_count = sum(1 for row in rows if row.get("status") == "keep")
    discard_count = sum(1 for row in rows if row.get("status") == "discard")
    crash_count = sum(1 for row in rows if row.get("status") == "crash")
    best_score = max((_safe_float(row.get("overall_score")) or 0.0) for row in rows) if rows else None
    latest_score = _safe_float(rows[-1].get("overall_score")) if rows else None
    previous_score = _safe_float(rows[-2].get("overall_score")) if len(rows) >= 2 else None

    repo_branch = repo.current_branch() if repo.is_repo() else "(not a git repo)"
    repo_commit = repo.current_commit(short=True) if repo.is_repo() and repo.has_commits() else "-"

    cards = [
        ("Experiments Logged", str(len(rows))),
        ("Best Iteration Score", f"{best_score:.4f}" if best_score is not None else "-"),
        ("Latest Iteration Score", f"{latest_score:.4f}" if latest_score is not None else "-"),
        ("Iteration Delta", _fmt_delta(latest_score, previous_score)),
        ("Latest Benchmark Score", f"{latest_run_score:.4f}" if latest_run_score is not None else "-"),
        ("Benchmark Delta", _fmt_delta(latest_run_score, previous_run_score)),
        ("Keep / Discard / Crash", f"{keep_count} / {discard_count} / {crash_count}"),
        ("Benchmark Cases", str(len(cases))),
    ]

    card_html = "\n".join(
        f"""
        <article class="metric-card">
          <div class="metric-label">{html.escape(label)}</div>
          <div class="metric-value">{html.escape(value)}</div>
        </article>
        """
        for label, value in cards
    )

    case_rows = "\n".join(
        f"""
        <tr>
          <td>{html.escape(case.id)}</td>
          <td>{html.escape(case.question)}</td>
          <td>{html.escape(case.evaluation_focus)}</td>
        </tr>
        """
        for case in cases
    )

    result_rows = "\n".join(
        f"""
        <tr>
          <td>{index}</td>
          <td><span class="status-pill {_status_class(row.get('status', ''))}">{html.escape(row.get('status', '-'))}</span></td>
          <td>{html.escape(row.get('commit', '-'))}</td>
          <td>{html.escape(row.get('overall_score', '-'))}</td>
          <td>{html.escape(row.get('description', '-'))}</td>
        </tr>
        """
        for index, row in enumerate(rows, start=1)
    ) or '<tr><td colspan="5" class="empty-cell">No results.tsv rows yet. Run <code>iterate --rounds 1</code>.</td></tr>'

    latest_case_rows = ""
    if latest_run:
        for report in latest_run.get("reports", []):
            case = report.get("case", {})
            score = report.get("score", {})
            flags = ", ".join(score.get("heuristic_flags", [])) or "-"
            latest_case_rows += f"""
            <tr>
              <td>{html.escape(str(case.get('id', '-')))}</td>
              <td>{html.escape(str(score.get('overall_score', '-')))}</td>
              <td>{html.escape(str(score.get('citation_quality', '-')))}</td>
              <td>{html.escape(str(score.get('recency_handling', '-')))}</td>
              <td>{html.escape(str(score.get('short_reason', '-')))}</td>
              <td>{html.escape(flags)}</td>
            </tr>
            """
    else:
        latest_case_rows = '<tr><td colspan="6" class="empty-cell">No benchmark reports available yet.</td></tr>'

    proposal_cards = "\n".join(
        f"""
        <article class="proposal-card">
          <div class="proposal-name">{html.escape(item['name'])}</div>
          <div class="proposal-meta">base_commit={html.escape(str(item['payload'].get('base_commit', '-')))}</div>
          <div class="proposal-desc">{html.escape(str(item['payload'].get('description', '-')))}</div>
        </article>
        """
        for item in proposals[:8]
    ) or '<div class="empty-state">No mutation proposals yet. Run <code>iterate</code> to generate them.</div>'

    recent_run_cards = "\n".join(
        f"""
        <article class="run-card">
          <div class="run-title">{html.escape(item['name'])}</div>
          <div class="run-score">{(_safe_float(item['summary'].get('overall_score')) or 0.0):.4f}</div>
          <div class="run-meta">{html.escape(item['updated_at'].strftime('%Y-%m-%d %H:%M:%S'))}</div>
          <div class="run-meta">cases={html.escape(str(item['summary'].get('case_count', '-')))}</div>
        </article>
        """
        for item in benchmark_runs[:8]
    ) or '<div class="empty-state">No benchmark summaries found under artifacts/.</div>'

    latest_prompt_run = prompt_runs[0] if prompt_runs else None
    latest_session = sessions[0] if sessions else None
    prompt_bundle_html = _render_prompt_bundle(latest_prompt_run)
    program_snapshot_html = _render_program_snapshot(current_program_path)
    session_preview_html = _render_session_preview(latest_session)

    latest_answer_preview = ""
    if latest_prompt_run:
        latest_answer_preview = latest_prompt_run.get("answer", "").strip()
    answer_preview_html = (
        f"<pre>{html.escape(latest_answer_preview[:4000])}</pre>"
        if latest_answer_preview
        else '<div class="empty-state">No recent answer preview available yet.</div>'
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Deep Research Lab Dashboard</title>
  <style>
    :root {{
      --bg: #f6f1e7;
      --panel: #fffaf0;
      --ink: #1e1b16;
      --muted: #6f675d;
      --line: #ddd3c2;
      --accent: #1f6f5f;
      --accent-2: #b3652d;
      --soft: #dcefe8;
      --keep: #176b54;
      --discard: #8d4f20;
      --crash: #a62f2f;
      --other: #555b6d;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
      color: var(--ink);
      background:
        radial-gradient(circle at top left, #efe4cb 0, transparent 24%),
        radial-gradient(circle at bottom right, #e0efe8 0, transparent 24%),
        linear-gradient(180deg, #f4efe7 0%, #f8f5ef 100%);
    }}
    .page {{
      max-width: 1380px;
      margin: 0 auto;
      padding: 28px 18px 56px;
    }}
    .hero {{
      background: linear-gradient(135deg, #17312b 0%, #295348 52%, #456d62 100%);
      color: white;
      border-radius: 24px;
      padding: 28px;
      box-shadow: 0 28px 60px rgba(23, 49, 43, 0.18);
    }}
    .hero h1 {{
      margin: 0 0 10px;
      font-size: clamp(28px, 4vw, 44px);
    }}
    .hero p {{
      margin: 0;
      max-width: 980px;
      line-height: 1.65;
      color: rgba(255,255,255,0.88);
    }}
    .hero-grid, .metrics, .loop-grid, .run-grid, .proposal-grid, .two-col, .triple-col, .case-bars {{
      display: grid;
      gap: 16px;
    }}
    .hero-grid {{
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      margin-top: 18px;
    }}
    .panel, .metric-card, .hero-card, .loop-step, .run-card, .proposal-card, .turn-card, .case-bar-card {{
      background: var(--panel);
      border-radius: 18px;
      border: 1px solid rgba(255,255,255,0.35);
      box-shadow: 0 14px 30px rgba(35, 35, 30, 0.06);
    }}
    .hero-card {{
      padding: 14px 16px;
      background: rgba(255,255,255,0.11);
      border-color: rgba(255,255,255,0.18);
    }}
    .hero-label, .metric-label, .section-kicker {{
      font-size: 12px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--muted);
    }}
    .hero .hero-label {{
      color: rgba(255,255,255,0.68);
    }}
    .hero-value {{
      margin-top: 8px;
      font-size: 15px;
      word-break: break-word;
    }}
    section {{
      margin-top: 26px;
    }}
    .section-head {{
      display: flex;
      justify-content: space-between;
      gap: 14px;
      align-items: end;
      margin-bottom: 14px;
    }}
    .section-head h2 {{
      margin: 4px 0 0;
      font-size: 24px;
    }}
    .section-head p {{
      margin: 0;
      color: var(--muted);
      line-height: 1.5;
    }}
    .metrics {{
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    }}
    .metric-card {{
      padding: 18px;
    }}
    .metric-value {{
      margin-top: 10px;
      font-size: 29px;
      font-weight: 700;
    }}
    .loop-grid {{
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    }}
    .loop-step {{
      padding: 18px;
      position: relative;
      overflow: hidden;
    }}
    .loop-step::after {{
      content: "";
      position: absolute;
      inset: auto -42px -42px auto;
      width: 130px;
      height: 130px;
      border-radius: 999px;
      background: var(--soft);
      opacity: 0.75;
    }}
    .step-number {{
      font-size: 13px;
      font-weight: 700;
      color: var(--accent);
    }}
    .loop-step h3 {{
      margin: 10px 0 8px;
      font-size: 18px;
    }}
    .loop-step p {{
      margin: 0;
      color: var(--muted);
      line-height: 1.6;
    }}
    .panel {{
      padding: 20px;
    }}
    .score-chart {{
      width: 100%;
      height: auto;
      display: block;
    }}
    .chart-grid line {{
      stroke: var(--line);
      stroke-width: 1;
    }}
    .chart-axis text {{
      fill: var(--muted);
      font-size: 12px;
    }}
    .chart-line {{
      fill: none;
      stroke: var(--accent);
      stroke-width: 4;
      stroke-linecap: round;
      stroke-linejoin: round;
    }}
    .chart-points circle {{
      fill: white;
      stroke-width: 3;
    }}
    .chart-points .status-keep {{
      stroke: var(--keep);
    }}
    .chart-points .status-discard {{
      stroke: var(--discard);
    }}
    .chart-points .status-crash {{
      stroke: var(--crash);
    }}
    .chart-points .status-other {{
      stroke: var(--other);
    }}
    .status-pill {{
      display: inline-flex;
      align-items: center;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 700;
      color: white;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }}
    .status-keep {{
      background: var(--keep);
    }}
    .status-discard {{
      background: var(--discard);
    }}
    .status-crash {{
      background: var(--crash);
    }}
    .status-other {{
      background: var(--other);
    }}
    .run-grid, .proposal-grid {{
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    }}
    .run-card, .proposal-card {{
      padding: 18px;
      background: linear-gradient(180deg, #fffef9 0%, #f8f2e6 100%);
    }}
    .run-title, .proposal-name {{
      font-weight: 700;
      line-height: 1.5;
    }}
    .run-score {{
      margin: 12px 0 4px;
      font-size: 28px;
      color: var(--accent);
    }}
    .run-meta, .proposal-meta {{
      color: var(--muted);
      font-size: 14px;
    }}
    .proposal-desc {{
      margin-top: 10px;
      line-height: 1.6;
    }}
    .two-col {{
      grid-template-columns: 1.2fr 0.8fr;
    }}
    .triple-col {{
      grid-template-columns: 1fr 1fr 1fr;
    }}
    .case-bars {{
      grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
    }}
    .case-bar-card {{
      padding: 16px;
    }}
    .case-bar-head {{
      display: flex;
      justify-content: space-between;
      gap: 12px;
      align-items: center;
      margin-bottom: 10px;
    }}
    .case-id {{
      font-weight: 700;
      line-height: 1.4;
    }}
    .case-score {{
      color: var(--accent);
      font-size: 22px;
      font-weight: 700;
    }}
    .case-bar-track {{
      height: 10px;
      border-radius: 999px;
      background: #ebe3d5;
      overflow: hidden;
    }}
    .case-bar-fill {{
      height: 100%;
      border-radius: inherit;
      background: linear-gradient(90deg, var(--accent) 0%, var(--accent-2) 100%);
    }}
    .case-bar-reason {{
      margin-top: 10px;
      color: var(--muted);
      line-height: 1.5;
      font-size: 14px;
    }}
    .prompt-block {{
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 0;
      overflow: hidden;
      background: #fffdf8;
    }}
    .prompt-block + .prompt-block {{
      margin-top: 12px;
    }}
    .prompt-block summary {{
      cursor: pointer;
      padding: 14px 16px;
      font-weight: 700;
      background: #f8f1e5;
    }}
    pre {{
      margin: 0;
      padding: 16px;
      white-space: pre-wrap;
      word-break: break-word;
      overflow-wrap: anywhere;
      font-size: 13px;
      line-height: 1.55;
      background: #fffdf9;
      border-radius: 14px;
      border: 1px solid var(--line);
    }}
    .prompt-block pre {{
      border: 0;
      border-top: 1px solid var(--line);
      border-radius: 0;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
    }}
    th, td {{
      padding: 12px 10px;
      border-bottom: 1px solid var(--line);
      text-align: left;
      vertical-align: top;
      line-height: 1.5;
    }}
    th {{
      font-size: 13px;
      color: var(--muted);
    }}
    .turn-card {{
      padding: 14px 16px;
      background: linear-gradient(180deg, #fffef9 0%, #fbf5ea 100%);
    }}
    .turn-card.user {{
      border-left: 4px solid var(--accent-2);
    }}
    .turn-card.assistant {{
      border-left: 4px solid var(--accent);
    }}
    .turn-role {{
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.08em;
      color: var(--muted);
      margin-bottom: 8px;
    }}
    .turn-content {{
      line-height: 1.65;
      white-space: pre-wrap;
      word-break: break-word;
    }}
    .empty-state, .empty-cell {{
      color: var(--muted);
      padding: 16px 0;
    }}
    code {{
      font-family: Consolas, "SFMono-Regular", monospace;
      font-size: 0.95em;
    }}
    @media (max-width: 980px) {{
      .two-col, .triple-col {{
        grid-template-columns: 1fr;
      }}
    }}
    @media (max-width: 720px) {{
      .page {{
        padding: 18px 14px 40px;
      }}
      .hero {{
        padding: 20px;
      }}
      .panel {{
        padding: 14px;
      }}
      th, td {{
        padding: 10px 8px;
      }}
    }}
  </style>
</head>
<body>
  <main class="page">
    <section class="hero">
      <div class="section-kicker">Deep Research Lab</div>
      <h1>Autoresearch Visual Dashboard</h1>
      <p>This dashboard makes the loop visible: the fixed benchmark, the editable <code>program.md</code>, the keep-or-discard decisions, the latest prompt bundle, and the score changes after each iteration. If you want to see autoresearch's edge, this is the evidence trail.</p>
      <div class="hero-grid">
        <article class="hero-card">
          <div class="hero-label">Branch</div>
          <div class="hero-value">{html.escape(repo_branch)}</div>
        </article>
        <article class="hero-card">
          <div class="hero-label">Commit</div>
          <div class="hero-value">{html.escape(repo_commit)}</div>
        </article>
        <article class="hero-card">
          <div class="hero-label">Backend</div>
          <div class="hero-value">{html.escape(runtime.backend)}</div>
        </article>
        <article class="hero-card">
          <div class="hero-label">Model</div>
          <div class="hero-value">{html.escape(runtime.model)}</div>
        </article>
      </div>
    </section>
    <section>
      <div class="section-head">
        <div>
          <div class="section-kicker">Scoreboard</div>
          <h2>What Improved</h2>
        </div>
        <p>Run <code>iterate --rounds 1</code> and refresh this page to immediately compare before-vs-after scores.</p>
      </div>
      <div class="metrics">
        {card_html}
      </div>
    </section>

    <section>
      <div class="section-head">
        <div>
          <div class="section-kicker">Why Autoresearch</div>
          <h2>Why This Loop Is Useful</h2>
        </div>
      </div>
      <div class="loop-grid">
        <article class="loop-step">
          <div class="step-number">01</div>
          <h3>Fixed Evaluation</h3>
          <p>Every candidate strategy faces the same benchmark set, so score changes mean something measurable.</p>
        </article>
        <article class="loop-step">
          <div class="step-number">02</div>
          <h3>Single Editable Target</h3>
          <p>The project mainly iterates on <code>program.md</code>, which keeps experimentation focused and understandable.</p>
        </article>
        <article class="loop-step">
          <div class="step-number">03</div>
          <h3>Keep or Roll Back</h3>
          <p>When a change does not beat the current best score, the repo resets back. This protects quality instead of accumulating prompt bloat.</p>
        </article>
        <article class="loop-step">
          <div class="step-number">04</div>
          <h3>Artifact Trail</h3>
          <p>Each run leaves prompts, answers, critiques, per-case scores, and mutation proposals, so you can audit what really happened.</p>
        </article>
        <article class="loop-step">
          <div class="step-number">05</div>
          <h3>Visible Delta</h3>
          <p>You can compare baseline vs later iterations and see whether the system actually got better at recency, citations, and uncertainty handling.</p>
        </article>
      </div>
    </section>

    <section>
      <div class="section-head">
        <div>
          <div class="section-kicker">Iteration Scores</div>
          <h2>Score History</h2>
        </div>
        <p>Source: <code>{html.escape(str(results_path))}</code></p>
      </div>
      <div class="panel">
        {_score_history_svg(rows)}
      </div>
    </section>

    <section class="two-col">
      <div>
        <div class="section-head">
          <div>
            <div class="section-kicker">Decisions</div>
            <h2>Iteration Timeline</h2>
          </div>
          <p>Shows which rounds were kept, discarded, or crashed.</p>
        </div>
        <div class="panel">
          <table>
            <thead>
              <tr>
                <th>#</th>
                <th>Status</th>
                <th>Commit</th>
                <th>Overall Score</th>
                <th>Description</th>
              </tr>
            </thead>
            <tbody>
              {result_rows}
            </tbody>
          </table>
        </div>
      </div>
      <div>
        <div class="section-head">
          <div>
            <div class="section-kicker">Mutation Proposals</div>
            <h2>Recent Prompt Changes</h2>
          </div>
        </div>
        <div class="proposal-grid">
          {proposal_cards}
        </div>
      </div>
    </section>

    <section>
      <div class="section-head">
        <div>
          <div class="section-kicker">Latest Benchmark</div>
          <h2>Per-Case Scores</h2>
        </div>
        <p>Latest benchmark run: <code>{html.escape(latest_run['name']) if latest_run else '-'}</code></p>
      </div>
      <div class="case-bars">
        {_case_score_bars(latest_run['reports'] if latest_run else [])}
      </div>
      <div class="panel" style="margin-top:16px;">
        <table>
          <thead>
            <tr>
              <th>Case</th>
              <th>Overall</th>
              <th>Citation</th>
              <th>Recency</th>
              <th>Reason</th>
              <th>Flags</th>
            </tr>
          </thead>
          <tbody>
            {latest_case_rows}
          </tbody>
        </table>
      </div>
    </section>

    <section>
      <div class="section-head">
        <div>
          <div class="section-kicker">Benchmark Runs</div>
          <h2>Recent Summaries</h2>
        </div>
        <p>Discovered under <code>{html.escape(str(artifacts_dir))}</code></p>
      </div>
      <div class="run-grid">
        {recent_run_cards}
      </div>
    </section>
    <section class="two-col">
      <div>
        <div class="section-head">
          <div>
            <div class="section-kicker">Optimization Target</div>
            <h2>Current program.md</h2>
          </div>
          <p>This is the strategy file autoresearch is trying to improve.</p>
        </div>
        <div class="panel">
          {program_snapshot_html}
        </div>
      </div>
      <div>
        <div class="section-head">
          <div>
            <div class="section-kicker">Prompt Bundle</div>
            <h2>Latest Real Prompts</h2>
          </div>
          <p>Captured from the most recent run under <code>{html.escape(latest_prompt_run['name']) if latest_prompt_run else '-'}</code></p>
        </div>
        <div class="panel">
          {prompt_bundle_html}
        </div>
      </div>
    </section>

    <section class="two-col">
      <div>
        <div class="section-head">
          <div>
            <div class="section-kicker">Latest Output</div>
            <h2>Answer Preview</h2>
          </div>
        </div>
        <div class="panel">
          {answer_preview_html}
        </div>
      </div>
      <div>
        <div class="section-head">
          <div>
            <div class="section-kicker">Memory</div>
            <h2>Latest Saved Session</h2>
          </div>
          <p>Session: <code>{html.escape(latest_session['name']) if latest_session else '-'}</code></p>
        </div>
        <div class="triple-col">
          {session_preview_html}
        </div>
      </div>
    </section>

    <section>
      <div class="section-head">
        <div>
          <div class="section-kicker">Benchmark Set</div>
          <h2>Current Evaluation Questions</h2>
        </div>
        <p>{html.escape(str(len(cases)))} cases loaded from <code>{html.escape(str(benchmark_path))}</code></p>
      </div>
      <div class="panel">
        <table>
          <thead>
            <tr>
              <th>ID</th>
              <th>Question</th>
              <th>Evaluation Focus</th>
            </tr>
          </thead>
          <tbody>
            {case_rows}
          </tbody>
        </table>
      </div>
    </section>
  </main>
</body>
</html>
""",
        encoding="utf-8",
    )
    return output_path
