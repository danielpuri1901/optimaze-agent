"""Git committer for `--repo` integration.

Clones (or reuses) a user repo, copies optimaze artifacts onto a fresh branch,
commits, pushes, and optionally opens a PR via `gh`. Subprocess-only — no
GitPython dep — and tolerant of push/PR failures (logs recovery instructions
and returns a CommitResult flagged accordingly).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class CommitArtifacts:
    best_config_json: Path
    tuning_report_md: Path
    trials_jsonl: Path
    formulation_diff: Path | None = None
    extra_files: dict[Path, Path] = field(default_factory=dict)


@dataclass
class CommitResult:
    branch_name: str
    commit_sha: str | None
    pushed: bool
    pr_url: str | None
    local_path: Path


class GitCommitterError(Exception):
    """Raised when a required git operation fails."""


_SLUG_RE = re.compile(r"[^A-Za-z0-9_-]+")


def _slugify(value: str) -> str:
    cleaned = _SLUG_RE.sub("-", value).strip("-")
    return cleaned or "instance"


class GitCommitter:
    def __init__(
        self,
        repo_url: str,
        *,
        workdir: Path | None = None,
        branch_prefix: str = "optimaze-tune",
        commit_author: str = "optimaze <bot@optimaze.dev>",
        open_pr: bool = True,
    ) -> None:
        self.repo_url = repo_url
        self.branch_prefix = branch_prefix
        self.commit_author = commit_author
        self.open_pr = open_pr
        if workdir is None:
            self._tempdir = tempfile.mkdtemp(prefix="optimaze-repo-")
            self.workdir = Path(self._tempdir)
            self._owns_workdir = True
        else:
            self.workdir = Path(workdir)
            self.workdir.mkdir(parents=True, exist_ok=True)
            self._tempdir = None
            self._owns_workdir = False
        self.local_path = self.workdir / "repo"

    def __enter__(self) -> GitCommitter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.cleanup()

    def cleanup(self) -> None:
        if self._owns_workdir and self.workdir.exists():
            shutil.rmtree(self.workdir, ignore_errors=True)

    def commit_artifacts(
        self,
        artifacts: CommitArtifacts,
        instance_id: str,
        rationale_short: str,
    ) -> CommitResult:
        self._clone_or_pull()
        branch_name = self._make_branch_name(instance_id)
        self._create_branch(branch_name)
        dest_dir = self.local_path / ".optimaze" / _slugify(instance_id)
        self._copy_artifacts(artifacts, dest_dir)
        self._git_add(dest_dir)
        commit_sha = self._commit(
            instance_id=instance_id,
            rationale_short=rationale_short,
            best_config_path=dest_dir / artifacts.best_config_json.name,
            trials_jsonl_path=dest_dir / artifacts.trials_jsonl.name,
        )
        pushed = self._push(branch_name)
        if not pushed:
            self._print_recovery_instructions(branch_name)
            return CommitResult(
                branch_name=branch_name,
                commit_sha=commit_sha,
                pushed=False,
                pr_url=None,
                local_path=self.local_path,
            )
        pr_url: str | None = None
        if self.open_pr:
            pr_url = self._open_pr(
                branch_name=branch_name,
                title=f"optimaze: tune {instance_id} — {rationale_short}",
                body_path=dest_dir / artifacts.tuning_report_md.name,
            )
        return CommitResult(
            branch_name=branch_name,
            commit_sha=commit_sha,
            pushed=True,
            pr_url=pr_url,
            local_path=self.local_path,
        )

    def _run(
        self,
        cmd: list[str],
        *,
        cwd: Path | None = None,
        input_text: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            input=input_text,
            capture_output=True,
            text=True,
            check=False,
        )

    def _require(
        self, result: subprocess.CompletedProcess[str], action: str
    ) -> subprocess.CompletedProcess[str]:
        if result.returncode != 0:
            raise GitCommitterError(
                f"{action} failed (exit {result.returncode}): {result.stderr.strip() or result.stdout.strip()}"
            )
        return result

    def _clone_or_pull(self) -> None:
        if self.local_path.exists() and (self.local_path / ".git").exists():
            self._require(
                self._run(["git", "fetch", "--all", "--prune"], cwd=self.local_path),
                "git fetch",
            )
            return
        if self.local_path.exists():
            shutil.rmtree(self.local_path)
        self._require(
            self._run(["git", "clone", self.repo_url, str(self.local_path)]),
            "git clone",
        )

    def _make_branch_name(self, instance_id: str) -> str:
        base = f"{self.branch_prefix}/{_slugify(instance_id)}-{int(time.time())}"
        existing = self._existing_branches()
        if base not in existing:
            return base
        suffix = 1
        while f"{base}-{suffix}" in existing:
            suffix += 1
        return f"{base}-{suffix}"

    def _existing_branches(self) -> set[str]:
        result = self._run(
            ["git", "branch", "--all", "--format=%(refname:short)"],
            cwd=self.local_path,
        )
        if result.returncode != 0:
            return set()
        names: set[str] = set()
        for line in result.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("origin/"):
                line = line[len("origin/") :]
            names.add(line)
        return names

    def _create_branch(self, branch_name: str) -> None:
        self._require(
            self._run(["git", "checkout", "-b", branch_name], cwd=self.local_path),
            f"git checkout -b {branch_name}",
        )

    def _copy_artifacts(self, artifacts: CommitArtifacts, dest_dir: Path) -> None:
        dest_dir.mkdir(parents=True, exist_ok=True)
        for src in (artifacts.best_config_json, artifacts.tuning_report_md, artifacts.trials_jsonl):
            shutil.copy2(src, dest_dir / src.name)
        if artifacts.formulation_diff is not None:
            shutil.copy2(artifacts.formulation_diff, dest_dir / artifacts.formulation_diff.name)
        for src_path, rel_dest in artifacts.extra_files.items():
            target = dest_dir / rel_dest
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_path, target)

    def _git_add(self, dest_dir: Path) -> None:
        rel = dest_dir.relative_to(self.local_path)
        self._require(
            self._run(["git", "add", "--", str(rel)], cwd=self.local_path),
            "git add",
        )

    def _commit(
        self,
        *,
        instance_id: str,
        rationale_short: str,
        best_config_path: Path,
        trials_jsonl_path: Path,
    ) -> str | None:
        message = self._format_commit_message(
            instance_id=instance_id,
            rationale_short=rationale_short,
            best_config_path=best_config_path,
            trials_jsonl_path=trials_jsonl_path,
        )
        commit = self._run(
            [
                "git",
                "-c",
                f"user.name={self._author_name()}",
                "-c",
                f"user.email={self._author_email()}",
                "commit",
                "-m",
                message,
                "--author",
                self.commit_author,
            ],
            cwd=self.local_path,
        )
        self._require(commit, "git commit")
        sha_result = self._run(["git", "rev-parse", "HEAD"], cwd=self.local_path)
        if sha_result.returncode != 0:
            return None
        return sha_result.stdout.strip() or None

    def _format_commit_message(
        self,
        *,
        instance_id: str,
        rationale_short: str,
        best_config_path: Path,
        trials_jsonl_path: Path,
    ) -> str:
        best_config_pretty = self._read_best_config(best_config_path)
        n_trials, improvement_pct = self._summarize_trials(trials_jsonl_path)
        improvement_str = (
            f"{improvement_pct:.1f}%" if improvement_pct is not None else "n/a"
        )
        return (
            f"optimaze: tune {instance_id}\n"
            f"\n"
            f"{rationale_short}\n"
            f"\n"
            f"Best config:\n"
            f"{best_config_pretty}\n"
            f"\n"
            f"Trials: {n_trials}, improvement: {improvement_str}"
        )

    @staticmethod
    def _read_best_config(path: Path) -> str:
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            return "{}"
        return json.dumps(data, indent=2, sort_keys=True)

    @staticmethod
    def _summarize_trials(path: Path) -> tuple[int, float | None]:
        try:
            lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
        except OSError:
            return 0, None
        n = len(lines)
        times: list[float] = []
        for ln in lines:
            try:
                row = json.loads(ln)
            except json.JSONDecodeError:
                continue
            t = row.get("solve_time_s")
            if isinstance(t, (int, float)):
                times.append(float(t))
        if len(times) < 2:
            return n, None
        baseline = times[0]
        best = min(times)
        if baseline <= 0:
            return n, None
        improvement = (baseline - best) / baseline * 100.0
        return n, improvement

    def _author_name(self) -> str:
        match = re.match(r"^(.*?)\s*<.*?>\s*$", self.commit_author)
        return match.group(1) if match else "optimaze"

    def _author_email(self) -> str:
        match = re.search(r"<(.+?)>", self.commit_author)
        return match.group(1) if match else "bot@optimaze.dev"

    def _push(self, branch_name: str) -> bool:
        result = self._run(
            ["git", "push", "-u", "origin", branch_name],
            cwd=self.local_path,
        )
        if result.returncode != 0:
            stderr = result.stderr.strip() or result.stdout.strip()
            print(f"optimaze: git push failed: {stderr}", file=sys.stderr)
            return False
        return True

    def _print_recovery_instructions(self, branch_name: str) -> None:
        print(
            "optimaze: artifacts committed locally but push failed.\n"
            f"  Local clone: {self.local_path}\n"
            f"  Branch:      {branch_name}\n"
            "  To recover:\n"
            f"    cd {self.local_path}\n"
            f"    git push -u origin {branch_name}",
            file=sys.stderr,
        )

    def _open_pr(self, *, branch_name: str, title: str, body_path: Path) -> str | None:
        if shutil.which("gh") is None:
            print(
                "optimaze: `gh` CLI not found; skipping PR creation.",
                file=sys.stderr,
            )
            return None
        try:
            body = body_path.read_text()
        except OSError:
            body = title
        result = self._run(
            [
                "gh",
                "pr",
                "create",
                "--title",
                title,
                "--body",
                body,
                "--base",
                "main",
                "--head",
                branch_name,
            ],
            cwd=self.local_path,
        )
        if result.returncode != 0:
            stderr = result.stderr.strip() or result.stdout.strip()
            print(f"optimaze: gh pr create failed: {stderr}", file=sys.stderr)
            return None
        url = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else None
        return url or None
