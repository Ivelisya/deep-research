from __future__ import annotations

import argparse
import webbrowser
from datetime import datetime
from pathlib import Path

from openai import AuthenticationError, PermissionDeniedError

from .benchmark import run_benchmark
from .config import ChatTurn
from .env import load_dotenv
from .git_ops import GitRepo
from .kimi_client import KimiClient, explain_api_error, resolve_runtime_config
from .loop import ensure_results_tsv, last_keep_commit, read_results, run_autoresearch_loop
from .program import load_program
from .runtime import load_session, run_research_turn, save_session
from .visualize import build_dashboard


def make_progress_printer(prefix: str):
    def emit(message: str) -> None:
        print(f"[{prefix}] {message}", flush=True)

    return emit


def add_runtime_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        default=None,
        help="模型名称。默认读取 KIMI_MODEL / MOONSHOT_MODEL / kimi-k2.5。",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="API 基础地址。默认读取 KIMI_BASE_URL / MOONSHOT_BASE_URL / https://api.moonshot.cn/v1。",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Autoresearch-style deep research chat with benchmark scoring and git keep/discard."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    setup_parser = subparsers.add_parser("setup", help="初始化 git 并创建 autoresearch 分支。")
    setup_parser.add_argument("--tag", default=None, help="分支标签。默认使用当天日期，例如 apr10。")
    setup_parser.add_argument("--branch-prefix", default="autoresearch")
    setup_parser.add_argument("--remote-url", default=None, help="可选的 GitHub 远端地址，会作为 origin 添加。")

    chat_parser = subparsers.add_parser("chat", help="运行一轮 deep research 对话。")
    chat_parser.add_argument("question", help="要调研的问题。")
    chat_parser.add_argument("--session", default="default", help="用于保存会话记忆的 session 名称。")
    chat_parser.add_argument("--fresh", action="store_true", help="忽略已保存的会话历史。")
    chat_parser.add_argument("--artifacts-dir", default="artifacts")
    add_runtime_args(chat_parser)

    bench_parser = subparsers.add_parser("benchmark", help="在当前 program 上运行固定 benchmark 题集。")
    bench_parser.add_argument("--benchmark-file", default="benchmarks/default.jsonl")
    bench_parser.add_argument("--artifacts-dir", default="artifacts")
    add_runtime_args(bench_parser)

    iterate_parser = subparsers.add_parser("iterate", help="运行 autoresearch 自迭代循环。")
    iterate_parser.add_argument("--benchmark-file", default="benchmarks/default.jsonl")
    iterate_parser.add_argument("--artifacts-dir", default="artifacts")
    iterate_parser.add_argument("--rounds", type=int, default=3)
    iterate_parser.add_argument("--forever", action="store_true")
    iterate_parser.add_argument("--push-on-keep", action="store_true")
    add_runtime_args(iterate_parser)

    restore_parser = subparsers.add_parser("restore", help="将 git 恢复到最近一次保留的 commit。")
    restore_parser.add_argument("--commit", default=None, help="恢复到指定 commit，而不是最近一次 keep。")

    push_parser = subparsers.add_parser("push", help="把当前分支推送到 origin。")
    push_parser.add_argument("--remote", default="origin")

    status_parser = subparsers.add_parser("status", help="显示 git 状态和实验结果状态。")
    status_parser.add_argument("--results-file", default="results.tsv")

    clear_session_parser = subparsers.add_parser("clear-session", help="清除保存的会话历史。")
    clear_session_parser.add_argument("--session", default="default", help="要清除的 session 名称。")
    clear_session_parser.add_argument("--all", action="store_true", help="清除 sessions 目录下的全部会话。")

    visualize_parser = subparsers.add_parser("visualize", help="生成本地 HTML 看板，展示 benchmark 和迭代结果。")
    visualize_parser.add_argument("--results-file", default="results.tsv")
    visualize_parser.add_argument("--benchmark-file", default="benchmarks/default.jsonl")
    visualize_parser.add_argument("--artifacts-dir", default="artifacts")
    visualize_parser.add_argument("--output", default="artifacts/dashboard.html")
    visualize_parser.add_argument("--open", action="store_true", dest="open_browser", help="生成后在默认浏览器中打开看板。")

    return parser


def default_tag() -> str:
    now = datetime.now()
    return now.strftime("%b%d").lower()


def build_client(args: argparse.Namespace) -> KimiClient:
    return KimiClient(model=getattr(args, "model", None), base_url=getattr(args, "base_url", None))


def build_dashboard_for_paths(
    *,
    benchmark_file: str = "benchmarks/default.jsonl",
    results_file: str = "results.tsv",
    artifacts_dir: str = "artifacts",
    output_file: str | None = None,
) -> Path:
    output_path = Path(output_file) if output_file else Path(artifacts_dir) / "dashboard.html"
    return build_dashboard(
        repo_root=Path.cwd(),
        benchmark_path=Path(benchmark_file),
        results_path=Path(results_file),
        artifacts_dir=Path(artifacts_dir),
        output_path=output_path,
        program_path=Path("program.md"),
        sessions_dir=Path("sessions"),
    )


def setup_repo(tag: str | None, branch_prefix: str, remote_url: str | None) -> None:
    repo = GitRepo(Path.cwd())
    if not repo.is_repo():
        repo.init()
    tracked_files = [
        ".gitignore",
        ".env.example",
        "README.md",
        "requirements.txt",
        "pyproject.toml",
        "program.md",
        "benchmarks",
        "src",
    ]
    ensure_results_tsv(Path("results.tsv"))
    if not repo.has_commits():
        repo.commit_paths(tracked_files, "baseline")
        repo.rename_current_branch("main")
    if remote_url and not repo.has_remote("origin"):
        repo.add_remote("origin", remote_url)

    branch = f"{branch_prefix}/{tag or default_tag()}"
    if repo.branch_exists(branch):
        raise RuntimeError(f"分支已存在：{branch}")
    repo.ensure_clean_tracked_files()
    repo.create_branch(branch)
    print(f"Initialized git branch: {branch}")
    print("results.tsv is ready and stays untracked.")


def run_chat_command(args: argparse.Namespace) -> None:
    client = build_client(args)
    progress = make_progress_printer("chat")
    progress(f"backend={client.runtime.backend} model={client.runtime.model}")
    program = load_program(Path("program.md"))
    sessions_dir = Path("sessions")
    session_path = sessions_dir / f"{args.session}.json"
    history = [] if args.fresh else load_session(session_path)
    output_dir = Path(args.artifacts_dir) / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-chat-{args.session}"
    run = run_research_turn(
        client,
        program=program,
        question=args.question,
        turns=history,
        output_dir=output_dir,
        progress_callback=progress,
    )
    history.extend(
        [
            ChatTurn(role="user", content=args.question),
            ChatTurn(role="assistant", content=run.answer),
        ]
    )
    save_session(session_path, history)
    print(run.answer)
    print(f"\n[artifacts={output_dir}]")
    dashboard_path = build_dashboard_for_paths(artifacts_dir=args.artifacts_dir)
    print(f"[dashboard={dashboard_path.resolve()}]")


def run_benchmark_command(args: argparse.Namespace) -> None:
    client = build_client(args)
    progress = make_progress_printer("benchmark")
    progress(f"backend={client.runtime.backend} model={client.runtime.model}")
    program = load_program(Path("program.md"))
    output_dir = Path(args.artifacts_dir) / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-benchmark"
    summary, _ = run_benchmark(
        client,
        program=program,
        benchmark_path=Path(args.benchmark_file),
        output_dir=output_dir,
        progress_callback=progress,
    )
    print(f"overall_score={summary.overall_score:.4f}")
    print(f"accuracy={summary.accuracy:.4f}")
    print(f"completeness={summary.completeness:.4f}")
    print(f"citation_quality={summary.citation_quality:.4f}")
    print(f"recency_handling={summary.recency_handling:.4f}")
    print(f"clarity={summary.clarity:.4f}")
    print(f"uncertainty_handling={summary.uncertainty_handling:.4f}")
    print(f"evidence_coverage={summary.evidence_coverage:.4f}")
    print(f"comparative_reasoning={summary.comparative_reasoning:.4f}")
    print(f"actionability={summary.actionability:.4f}")
    print(f"case_count={summary.case_count}")
    print(f"[artifacts={output_dir}]")
    dashboard_path = build_dashboard_for_paths(
        benchmark_file=args.benchmark_file,
        artifacts_dir=args.artifacts_dir,
    )
    print(f"[dashboard={dashboard_path.resolve()}]")


def run_iterate_command(args: argparse.Namespace) -> None:
    client = build_client(args)
    progress = make_progress_printer("iterate")
    progress(f"backend={client.runtime.backend} model={client.runtime.model}")
    summary = run_autoresearch_loop(
        client,
        repo_root=Path.cwd(),
        program_path=Path("program.md"),
        benchmark_path=Path(args.benchmark_file),
        artifacts_root=Path(args.artifacts_dir),
        results_path=Path("results.tsv"),
        rounds=None if args.forever else args.rounds,
        forever=args.forever,
        push_on_keep=args.push_on_keep,
        progress_callback=progress,
    )
    print(f"best_overall_score={summary.overall_score:.4f}")
    dashboard_path = build_dashboard_for_paths(
        benchmark_file=args.benchmark_file,
        artifacts_dir=args.artifacts_dir,
    )
    print(f"[dashboard={dashboard_path.resolve()}]")


def run_restore_command(args: argparse.Namespace) -> None:
    repo = GitRepo(Path.cwd())
    if not repo.is_repo():
        raise RuntimeError("Not a git repository.")
    repo.ensure_clean_tracked_files()
    target = args.commit or last_keep_commit(Path("results.tsv"))
    if not target:
        raise RuntimeError("Could not find a keep commit in results.tsv.")
    repo.reset_hard(target)
    print(f"Restored to {target}")


def run_push_command(args: argparse.Namespace) -> None:
    repo = GitRepo(Path.cwd())
    if not repo.is_repo():
        raise RuntimeError("Not a git repository.")
    if not repo.has_remote(args.remote):
        raise RuntimeError(f"No git remote named {args.remote}.")
    repo.push_current(args.remote)
    print(f"Pushed {repo.current_branch()} to {args.remote}")


def run_status_command(args: argparse.Namespace) -> None:
    repo = GitRepo(Path.cwd())
    if repo.is_repo():
        print(f"branch={repo.current_branch()}")
        if repo.has_commits():
            print(f"commit={repo.current_commit(short=True)}")
    else:
        print("branch=(not a git repo)")
    runtime = resolve_runtime_config()
    print(f"backend={runtime.backend}")
    print(f"model={runtime.model}")
    print(f"base_url={runtime.base_url}")
    print(f"api_key_present={bool(runtime.api_key)}")
    print(f"api_key_source={runtime.api_key_source}")
    print(f"api_key_kind={runtime.api_key_kind}")
    print(f"config_compatibility={runtime.compatibility}")
    if runtime.recommendation:
        print(f"recommendation={runtime.recommendation}")
    rows = read_results(Path(args.results_file))
    print(f"results_rows={len(rows)}")
    if rows:
        last = rows[-1]
        print(f"last_status={last['status']}")
        print(f"last_score={last['overall_score']}")
        print(f"last_description={last['description']}")


def run_clear_session_command(args: argparse.Namespace) -> None:
    sessions_dir = Path("sessions")
    sessions_dir.mkdir(parents=True, exist_ok=True)

    if args.all:
        targets = sorted(sessions_dir.glob("*.json"))
        if not targets:
            print("sessions 目录下没有可清除的会话文件。")
        else:
            for path in targets:
                path.unlink()
            print(f"已清除 {len(targets)} 个会话文件。")
    else:
        target = sessions_dir / f"{args.session}.json"
        if not target.exists():
            print(f"未找到会话文件：{target}")
        else:
            target.unlink()
            print(f"已清除会话：{args.session}")

    dashboard_path = build_dashboard_for_paths()
    print(f"[dashboard={dashboard_path.resolve()}]")


def run_visualize_command(args: argparse.Namespace) -> None:
    output_path = build_dashboard_for_paths(
        benchmark_file=args.benchmark_file,
        results_file=args.results_file,
        artifacts_dir=args.artifacts_dir,
        output_file=args.output,
    )
    print(f"dashboard={output_path.resolve()}")
    if args.open_browser:
        webbrowser.open(output_path.resolve().as_uri())


def main() -> None:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.command == "setup":
            setup_repo(args.tag, args.branch_prefix, args.remote_url)
        elif args.command == "chat":
            run_chat_command(args)
        elif args.command == "benchmark":
            run_benchmark_command(args)
        elif args.command == "iterate":
            run_iterate_command(args)
        elif args.command == "restore":
            run_restore_command(args)
        elif args.command == "push":
            run_push_command(args)
        elif args.command == "status":
            run_status_command(args)
        elif args.command == "clear-session":
            run_clear_session_command(args)
        elif args.command == "visualize":
            run_visualize_command(args)
    except AuthenticationError as exc:
        raise SystemExit(explain_api_error(exc, model=getattr(args, "model", None), base_url=getattr(args, "base_url", None)))
    except PermissionDeniedError as exc:
        raise SystemExit(explain_api_error(exc, model=getattr(args, "model", None), base_url=getattr(args, "base_url", None)))
    except KeyboardInterrupt:
        raise SystemExit("Interrupted by user.")
    except Exception as exc:
        raise SystemExit(f"Error: {exc}")


if __name__ == "__main__":
    main()
