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


def _status_label(status: str) -> str:
    return {
        "keep": "保留",
        "discard": "丢弃",
        "crash": "崩溃",
    }.get(status, status or "-")


def _result_kind(row: dict[str, str], index: int) -> str:
    description = (row.get("description") or "").strip().lower()
    if description == "baseline":
        return "基线版本"
    return f"实验第 {index} 条"


def _result_summary(row: dict[str, str]) -> str:
    description = (row.get("description") or "").strip()
    if not description:
        return "-"
    if description.lower() == "baseline":
        return "当前起点版本的基准测试结果"
    return description


def _score_history_svg(rows: list[dict[str, str]]) -> str:
    points = [_safe_float(row.get("overall_score")) for row in rows]
    values = [value for value in points if value is not None]
    if not values:
        return '<div class="empty-state">目前还没有实验结果。先运行 <code>iterate --rounds 1</code> 来生成历史记录。</div>'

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
<svg viewBox="0 0 {width} {height}" class="score-chart" role="img" aria-label="分数历史">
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
        return '<div class="empty-state">目前还没有案例级别分数。</div>'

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


def _latest_summary_metric_cards(summary: dict[str, Any] | None) -> str:
    if not summary:
        return '<div class="empty-state">目前还没有最新 benchmark 摘要。</div>'

    metric_pairs = [
        ("准确性", summary.get("accuracy")),
        ("完整性", summary.get("completeness")),
        ("引用质量", summary.get("citation_quality")),
        ("时效处理", summary.get("recency_handling")),
        ("清晰度", summary.get("clarity")),
        ("不确定性处理", summary.get("uncertainty_handling")),
        ("证据覆盖", summary.get("evidence_coverage")),
        ("比较推理", summary.get("comparative_reasoning")),
        ("可执行性", summary.get("actionability")),
    ]
    cards = []
    for label, raw_value in metric_pairs:
        value = _safe_float(raw_value)
        display = f"{value:.4f}" if value is not None else "-"
        cards.append(
            f"""
            <article class="metric-card">
              <div class="metric-label">{html.escape(label)}</div>
              <div class="metric-value">{html.escape(display)}</div>
            </article>
            """
        )
    return "\n".join(cards)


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
        return '<div class="empty-state">目前还没有保存的会话历史。</div>'

    turns = session.get("turns", [])
    cards = []
    for turn in turns[-6:]:
        role = str(turn.get("role", "unknown"))
        content = str(turn.get("content", ""))
        role_label = {"user": "用户", "assistant": "助手", "system": "系统"}.get(role, role.upper())
        cards.append(
            f"""
            <article class="turn-card {html.escape(role)}">
              <div class="turn-role">{html.escape(role_label)}</div>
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
        return '<div class="empty-state">目前还没有采集到 prompt 组合。请在最新改动后运行 <code>chat</code> 或 <code>benchmark</code>。</div>'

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
        return '<div class="empty-state">最近一次运行中没有找到 prompt 文件。</div>'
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
    latest_keep = next((row for row in reversed(rows) if row.get("status") == "keep"), None)
    baseline_row = next((row for row in rows if (row.get("description") or "").lower() == "baseline"), None)

    repo_branch = repo.current_branch() if repo.is_repo() else "(not a git repo)"
    repo_commit = repo.current_commit(short=True) if repo.is_repo() and repo.has_commits() else "-"

    cards = [
        ("已记录实验数", str(len(rows))),
        ("最佳迭代分数", f"{best_score:.4f}" if best_score is not None else "-"),
        ("最新迭代分数", f"{latest_score:.4f}" if latest_score is not None else "-"),
        ("迭代分数变化", _fmt_delta(latest_score, previous_score)),
        ("最新 Benchmark 分数", f"{latest_run_score:.4f}" if latest_run_score is not None else "-"),
        ("Benchmark 分数变化", _fmt_delta(latest_run_score, previous_run_score)),
        ("保留 / 丢弃 / 崩溃", f"{keep_count} / {discard_count} / {crash_count}"),
        ("Benchmark 案例数", str(len(cases))),
        ("基线提交", str(baseline_row.get("commit", "-")) if baseline_row else "-"),
        ("最新保留提交", str(latest_keep.get("commit", "-")) if latest_keep else "-"),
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
          <td>{html.escape(_result_kind(row, index))}</td>
          <td><span class="status-pill {_status_class(row.get('status', ''))}">{html.escape(_status_label(row.get('status', '-')))}</span></td>
          <td>{html.escape(row.get('commit', '-'))}</td>
          <td>{html.escape(row.get('overall_score', '-'))}</td>
          <td>{html.escape(row.get('citation_quality', row.get('citation_score', '-')))}</td>
          <td>{html.escape(_result_summary(row))}</td>
        </tr>
        """
        for index, row in enumerate(rows, start=1)
    ) or '<tr><td colspan="6" class="empty-cell">目前 results.tsv 还没有记录。请先运行 <code>iterate --rounds 1</code>。</td></tr>'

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
              <td>{html.escape(str(score.get('accuracy', '-')))}</td>
              <td>{html.escape(str(score.get('citation_quality', '-')))}</td>
              <td>{html.escape(str(score.get('evidence_coverage', '-')))}</td>
              <td>{html.escape(str(score.get('comparative_reasoning', '-')))}</td>
              <td>{html.escape(str(score.get('actionability', '-')))}</td>
              <td>{html.escape(str(score.get('short_reason', '-')))}</td>
              <td>{html.escape(flags)}</td>
            </tr>
            """
    else:
        latest_case_rows = '<tr><td colspan="9" class="empty-cell">目前还没有 benchmark 报告。</td></tr>'

    proposal_cards = "\n".join(
        f"""
        <article class="proposal-card">
          <div class="proposal-name">{html.escape(item['name'])}</div>
          <div class="proposal-meta">基线提交={html.escape(str(item['payload'].get('base_commit', '-')))}</div>
          <div class="proposal-desc">{html.escape(str(item['payload'].get('description', '-')))}</div>
        </article>
        """
        for item in proposals[:8]
    ) or '<div class="empty-state">目前还没有变异提案。请先运行 <code>iterate</code> 来生成。</div>'

    latest_result_explainer = f"""
    <div class="panel" style="margin-top:16px; padding:18px;">
      <div class="section-kicker">如何阅读</div>
      <div style="font-size:20px; font-weight:700; margin-top:6px;">实验账本说明</div>
      <p style="margin:10px 0 0; color:var(--muted); line-height:1.65;">
        每一行都代表一次被记录的实验版本。<code>基线版本</code> 是当前起点的 benchmark 成绩；
        后续行是模型提出 prompt 改动后的候选版本。<code>保留</code> 代表这版分数更高并留下来，
        <code>丢弃</code> 代表跑过但没有超过当前最佳，<code>崩溃</code> 代表这轮执行失败。
      </p>
    </div>
    """

    recent_run_cards = "\n".join(
        f"""
        <article class="run-card">
          <div class="run-title">{html.escape(item['name'])}</div>
          <div class="run-score">{(_safe_float(item['summary'].get('overall_score')) or 0.0):.4f}</div>
          <div class="run-meta">{html.escape(item['updated_at'].strftime('%Y-%m-%d %H:%M:%S'))}</div>
          <div class="run-meta">案例数={html.escape(str(item['summary'].get('case_count', '-')))}</div>
        </article>
        """
        for item in benchmark_runs[:8]
    ) or '<div class="empty-state">在 artifacts/ 下还没有找到 benchmark 摘要。</div>'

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
        else '<div class="empty-state">目前还没有最近一次回答预览。</div>'
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Deep Research 实验看板</title>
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
      <div class="section-kicker">Deep Research 实验室</div>
      <h1>Autoresearch 可视化看板</h1>
      <p>这个看板会把整个循环直接展示出来：固定 benchmark、可编辑的 <code>program.md</code>、每轮保留或回滚的决策、最近一次真实 prompt 组合，以及每轮迭代后的分数变化。如果你想看到 autoresearch 的价值，这里就是证据链。</p>
      <div class="hero-grid">
        <article class="hero-card">
          <div class="hero-label">分支</div>
          <div class="hero-value">{html.escape(repo_branch)}</div>
        </article>
        <article class="hero-card">
          <div class="hero-label">提交</div>
          <div class="hero-value">{html.escape(repo_commit)}</div>
        </article>
        <article class="hero-card">
          <div class="hero-label">后端</div>
          <div class="hero-value">{html.escape(runtime.backend)}</div>
        </article>
        <article class="hero-card">
          <div class="hero-label">模型</div>
          <div class="hero-value">{html.escape(runtime.model)}</div>
        </article>
      </div>
    </section>
    <section>
      <div class="section-head">
        <div>
          <div class="section-kicker">分数面板</div>
          <h2>这次提升了什么</h2>
        </div>
        <p>运行 <code>iterate --rounds 1</code> 后刷新页面，就能立刻看到改进前后的分数对比。</p>
      </div>
      <div class="metrics">
        {card_html}
      </div>
    </section>

    <section>
      <div class="section-head">
        <div>
          <div class="section-kicker">Autoresearch 的价值</div>
          <h2>为什么这个循环有用</h2>
        </div>
      </div>
      <div class="loop-grid">
        <article class="loop-step">
          <div class="step-number">01</div>
          <h3>固定评测</h3>
          <p>每个候选策略都面对同一套 benchmark，因此分数变化是可比较、可衡量的。</p>
        </article>
        <article class="loop-step">
          <div class="step-number">02</div>
          <h3>单一优化对象</h3>
          <p>项目主要迭代的是 <code>program.md</code>，这让实验目标足够聚焦，也更容易理解。</p>
        </article>
        <article class="loop-step">
          <div class="step-number">03</div>
          <h3>保留或回滚</h3>
          <p>如果改动没有超过当前最佳分数，仓库就会回滚。这能防止 prompt 一路膨胀、质量却越来越差。</p>
        </article>
        <article class="loop-step">
          <div class="step-number">04</div>
          <h3>产物留痕</h3>
          <p>每次运行都会留下 prompt、回答、批判、逐题分数和 mutation 提案，你可以回溯到底发生了什么。</p>
        </article>
        <article class="loop-step">
          <div class="step-number">05</div>
          <h3>可见的增量</h3>
          <p>你可以对比 baseline 和后续版本，直接看到系统是否真的在时效性、引用和不确定性处理上变强了。</p>
        </article>
      </div>
    </section>

    <section>
      <div class="section-head">
        <div>
          <div class="section-kicker">迭代分数</div>
          <h2>分数历史</h2>
        </div>
        <p>数据来源：<code>{html.escape(str(results_path))}</code></p>
      </div>
      <div class="panel">
        {_score_history_svg(rows)}
      </div>
    </section>

    <section class="two-col">
      <div>
        <div class="section-head">
          <div>
            <div class="section-kicker">决策记录</div>
            <h2>迭代时间线</h2>
          </div>
          <p>这里会显示每一轮是被保留、丢弃还是发生崩溃。</p>
        </div>
        <div class="panel">
          <table>
            <thead>
              <tr>
                <th>#</th>
                <th>记录类型</th>
                <th>实验结论</th>
                <th>提交</th>
                <th>总分</th>
                <th>引用质量</th>
                <th>说明</th>
              </tr>
            </thead>
            <tbody>
              {result_rows}
            </tbody>
          </table>
        </div>
        {latest_result_explainer}
      </div>
      <div>
        <div class="section-head">
          <div>
            <div class="section-kicker">变异提案</div>
            <h2>最近的提示词改动</h2>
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
          <div class="section-kicker">最新 Benchmark</div>
          <h2>逐题分数</h2>
        </div>
        <p>最近一次 benchmark 运行：<code>{html.escape(latest_run['name']) if latest_run else '-'}</code></p>
      </div>
      <div class="case-bars">
        {_case_score_bars(latest_run['reports'] if latest_run else [])}
      </div>
      <div class="metrics" style="margin-top:16px;">
        {_latest_summary_metric_cards(latest_run['summary'] if latest_run else None)}
      </div>
      <div class="panel" style="margin-top:16px;">
        <table>
          <thead>
            <tr>
              <th>案例</th>
              <th>总分</th>
              <th>准确性</th>
              <th>引用质量</th>
              <th>证据覆盖</th>
              <th>比较推理</th>
              <th>可执行性</th>
              <th>原因</th>
              <th>标记</th>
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
          <div class="section-kicker">Benchmark 运行</div>
          <h2>最近摘要</h2>
        </div>
        <p>从 <code>{html.escape(str(artifacts_dir))}</code> 中发现</p>
      </div>
      <div class="run-grid">
        {recent_run_cards}
      </div>
    </section>
    <section class="two-col">
      <div>
        <div class="section-head">
          <div>
            <div class="section-kicker">优化目标</div>
            <h2>当前的 program.md</h2>
          </div>
          <p>这就是 autoresearch 正在尝试优化的策略文件。</p>
        </div>
        <div class="panel">
          {program_snapshot_html}
        </div>
      </div>
      <div>
        <div class="section-head">
          <div>
            <div class="section-kicker">Prompt 组合</div>
            <h2>最近一次真实 Prompt</h2>
          </div>
          <p>采集自最近一次运行：<code>{html.escape(latest_prompt_run['name']) if latest_prompt_run else '-'}</code></p>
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
            <div class="section-kicker">最近输出</div>
            <h2>回答预览</h2>
          </div>
        </div>
        <div class="panel">
          {answer_preview_html}
        </div>
      </div>
      <div>
        <div class="section-head">
          <div>
            <div class="section-kicker">记忆</div>
            <h2>最近保存的会话</h2>
          </div>
          <p>会话：<code>{html.escape(latest_session['name']) if latest_session else '-'}</code></p>
        </div>
        <div class="triple-col">
          {session_preview_html}
        </div>
      </div>
    </section>

    <section>
      <div class="section-head">
        <div>
          <div class="section-kicker">Benchmark 题集</div>
          <h2>当前评测问题</h2>
        </div>
        <p>已从 <code>{html.escape(str(benchmark_path))}</code> 载入 {html.escape(str(len(cases)))} 个案例</p>
      </div>
      <div class="panel">
        <table>
          <thead>
            <tr>
              <th>ID</th>
              <th>问题</th>
              <th>评测重点</th>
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
