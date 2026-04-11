from __future__ import annotations

import subprocess
from pathlib import Path


class GitRepo:
    def __init__(self, root: Path) -> None:
        self.root = root

    def run(self, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=self.root,
            check=check,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

    def is_repo(self) -> bool:
        result = self.run("rev-parse", "--is-inside-work-tree", check=False)
        return result.returncode == 0 and result.stdout.strip() == "true"

    def init(self) -> None:
        self.run("init")

    def has_commits(self) -> bool:
        return self.run("rev-parse", "--verify", "HEAD", check=False).returncode == 0

    def current_branch(self) -> str:
        return self.run("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()

    def current_commit(self, short: bool = False) -> str:
        args = ["rev-parse"]
        if short:
            args.append("--short")
        args.append("HEAD")
        return self.run(*args).stdout.strip()

    def branch_exists(self, branch: str) -> bool:
        return self.run("show-ref", "--verify", f"refs/heads/{branch}", check=False).returncode == 0

    def create_branch(self, branch: str) -> None:
        self.run("checkout", "-b", branch)

    def rename_current_branch(self, branch: str) -> None:
        self.run("branch", "-M", branch)

    def ensure_clean_tracked_files(self) -> None:
        if self.run("diff", "--quiet", check=False).returncode != 0:
            raise RuntimeError("Tracked working tree changes detected. Commit or stash them first.")
        if self.run("diff", "--cached", "--quiet", check=False).returncode != 0:
            raise RuntimeError("Staged changes detected. Commit or unstage them first.")

    def commit_paths(self, paths: list[str], message: str) -> str:
        self.run("add", *paths)
        self.run("commit", "-m", message)
        return self.current_commit(short=True)

    def reset_hard(self, target: str) -> None:
        self.run("reset", "--hard", target)

    def has_remote(self, remote: str = "origin") -> bool:
        return self.run("remote", "get-url", remote, check=False).returncode == 0

    def add_remote(self, remote: str, url: str) -> None:
        self.run("remote", "add", remote, url)

    def push_current(self, remote: str = "origin") -> None:
        branch = self.current_branch()
        self.run("push", "--set-upstream", remote, branch)
