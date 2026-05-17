"""Unit tests for the GitCommitter integration.

Subprocess and `shutil.which` are mocked so no real git/gh/network calls happen.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from optimaze.integrations.git_committer import (
    CommitArtifacts,
    GitCommitter,
    GitCommitterError,
    _slugify,
)


def _completed(
    args: list[str] | None = None,
    *,
    returncode: int = 0,
    stdout: str = "",
    stderr: str = "",
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(
        args=args or [],
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
    )


@pytest.fixture
def artifacts(tmp_path: Path) -> CommitArtifacts:
    best = tmp_path / "best_config.json"
    best.write_text(json.dumps({"Method": 2, "MIPFocus": 1, "Heuristics": 0.25}))
    report = tmp_path / "tuning_report.md"
    report.write_text("# Tuning report\n\nWent fast.\n")
    trials = tmp_path / "trials.jsonl"
    trials.write_text(
        "\n".join(
            [
                json.dumps({"trial_id": "t0", "solve_time_s": 10.0}),
                json.dumps({"trial_id": "t1", "solve_time_s": 8.0}),
                json.dumps({"trial_id": "t2", "solve_time_s": 5.0}),
            ]
        )
        + "\n"
    )
    return CommitArtifacts(
        best_config_json=best,
        tuning_report_md=report,
        trials_jsonl=trials,
    )


class _RunRecorder:
    """Configurable replacement for subprocess.run that records every call."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.handlers: list = []
        self.default_stdout = ""

    def add(self, predicate, *, returncode: int = 0, stdout: str = "", stderr: str = "") -> None:
        self.handlers.append((predicate, returncode, stdout, stderr))

    def __call__(self, cmd, **kwargs):  # type: ignore[no-untyped-def]
        self.calls.append(list(cmd))
        for predicate, rc, out, err in self.handlers:
            if predicate(cmd):
                return _completed(cmd, returncode=rc, stdout=out, stderr=err)
        return _completed(cmd, returncode=0, stdout=self.default_stdout)


def _cmd_starts_with(prefix: list[str]):
    def _pred(cmd: list[str]) -> bool:
        return list(cmd[: len(prefix)]) == prefix
    return _pred


def _contains(*tokens: str):
    def _pred(cmd: list[str]) -> bool:
        return all(t in cmd for t in tokens)
    return _pred


def _make_committer(tmp_path: Path, *, open_pr: bool = True) -> GitCommitter:
    return GitCommitter(
        repo_url="https://github.com/example/repo.git",
        workdir=tmp_path / "wd",
        open_pr=open_pr,
    )


def _seed_clone(local_path: Path) -> None:
    """Simulate `git clone` having created the repo on disk."""
    local_path.mkdir(parents=True, exist_ok=True)
    (local_path / ".git").mkdir(exist_ok=True)


def test_slugify_handles_special_chars() -> None:
    assert _slugify("miplib/air05") == "miplib-air05"
    assert _slugify("foo.bar baz") == "foo-bar-baz"
    assert _slugify("///") == "instance"
    assert _slugify("clean_id-1") == "clean_id-1"


def test_branch_name_uses_slug_and_timestamp(tmp_path: Path) -> None:
    committer = _make_committer(tmp_path)
    _seed_clone(committer.local_path)
    recorder = _RunRecorder()
    recorder.add(_cmd_starts_with(["git", "branch"]), stdout="")
    with patch("subprocess.run", recorder):
        name = committer._make_branch_name("miplib/air05")
    assert name.startswith("optimaze-tune/miplib-air05-")
    assert name.split("-")[-1].isdigit()


def test_branch_name_idempotency_suffixes(tmp_path: Path) -> None:
    committer = _make_committer(tmp_path)
    _seed_clone(committer.local_path)
    recorder = _RunRecorder()
    # Pretend two collisions already exist on the remote.
    def _branch_list(cmd: list[str]) -> bool:
        return cmd[:2] == ["git", "branch"]

    with patch("time.time", return_value=1700000000):
        base = "optimaze-tune/inst-1700000000"
        recorder.add(_branch_list, stdout=f"{base}\norigin/{base}-1\n")
        with patch("subprocess.run", recorder):
            name = committer._make_branch_name("inst")
    assert name == f"{base}-2"


def test_full_flow_happy_path(tmp_path: Path, artifacts: CommitArtifacts) -> None:
    committer = _make_committer(tmp_path)
    recorder = _RunRecorder()

    def _clone(cmd: list[str]) -> bool:
        if cmd[:2] != ["git", "clone"]:
            return False
        _seed_clone(committer.local_path)
        return True

    recorder.add(_clone)
    recorder.add(_cmd_starts_with(["git", "branch"]), stdout="")
    recorder.add(_cmd_starts_with(["gh", "pr", "create"]), stdout="https://github.com/example/repo/pull/42\n")
    recorder.add(lambda c: c[:2] == ["git", "rev-parse"], stdout="deadbeefcafe\n")

    with (
        patch("subprocess.run", recorder),
        patch("shutil.which", return_value="/usr/local/bin/gh"),
        patch("time.time", return_value=1700000000),
    ):
        result = committer.commit_artifacts(artifacts, "miplib/air05", "Tried Method=2")

    def _label(cmd: list[str]) -> str:
        if cmd[0] != "git":
            return cmd[0]
        i = 1
        while i < len(cmd):
            if cmd[i] == "-c":
                i += 2
                continue
            if cmd[i].startswith("-"):
                i += 1
                continue
            return cmd[i]
        return cmd[1]

    sequence = [_label(c) for c in recorder.calls]
    # Order: clone → (branch list) → checkout -b → add → commit → rev-parse → push → gh pr create
    assert sequence.index("clone") < sequence.index("checkout")
    assert sequence.index("checkout") < sequence.index("add")
    assert sequence.index("add") < sequence.index("commit")
    assert sequence.index("commit") < sequence.index("push")
    assert sequence.index("push") < sequence.index("gh")

    assert result.pushed is True
    assert result.pr_url == "https://github.com/example/repo/pull/42"
    assert result.commit_sha == "deadbeefcafe"
    assert result.branch_name.startswith("optimaze-tune/miplib-air05-")


def test_commit_message_format(tmp_path: Path, artifacts: CommitArtifacts) -> None:
    committer = _make_committer(tmp_path)
    _seed_clone(committer.local_path)
    dest = committer.local_path / ".optimaze" / "miplib-air05"
    committer._copy_artifacts(artifacts, dest)
    message = committer._format_commit_message(
        instance_id="miplib/air05",
        rationale_short="Tried Method=2 and tighter cuts",
        best_config_path=dest / artifacts.best_config_json.name,
        trials_jsonl_path=dest / artifacts.trials_jsonl.name,
    )
    assert message.startswith("optimaze: tune miplib/air05\n")
    assert "Tried Method=2 and tighter cuts" in message
    assert "Best config:" in message
    # Pretty-printed JSON should have indented keys.
    assert '"Method": 2' in message
    assert '"MIPFocus": 1' in message
    # 3 trials, baseline 10 → best 5 → 50.0% improvement.
    assert "Trials: 3, improvement: 50.0%" in message


def test_commit_message_handles_missing_data(tmp_path: Path) -> None:
    committer = _make_committer(tmp_path)
    _seed_clone(committer.local_path)
    empty_best = tmp_path / "empty.json"
    empty_best.write_text("not json")
    empty_trials = tmp_path / "empty.jsonl"
    empty_trials.write_text("")
    msg = committer._format_commit_message(
        instance_id="x",
        rationale_short="r",
        best_config_path=empty_best,
        trials_jsonl_path=empty_trials,
    )
    assert "Trials: 0, improvement: n/a" in msg
    assert "{}" in msg


def test_push_failure_returns_unpushed_no_raise(
    tmp_path: Path, artifacts: CommitArtifacts, capsys: pytest.CaptureFixture[str]
) -> None:
    committer = _make_committer(tmp_path)
    recorder = _RunRecorder()

    def _clone(cmd: list[str]) -> bool:
        if cmd[:2] != ["git", "clone"]:
            return False
        _seed_clone(committer.local_path)
        return True

    recorder.add(_clone)
    recorder.add(_cmd_starts_with(["git", "branch"]), stdout="")
    recorder.add(_cmd_starts_with(["git", "push"]), returncode=1, stderr="auth denied")
    recorder.add(lambda c: c[:2] == ["git", "rev-parse"], stdout="abc123\n")

    with (
        patch("subprocess.run", recorder),
        patch("shutil.which", return_value="/usr/local/bin/gh"),
    ):
        result = committer.commit_artifacts(artifacts, "inst", "r")

    assert result.pushed is False
    assert result.pr_url is None
    assert result.commit_sha == "abc123"
    captured = capsys.readouterr()
    assert "push failed" in captured.err
    assert "To recover" in captured.err
    assert result.branch_name in captured.err


def test_missing_gh_cli_no_pr(
    tmp_path: Path, artifacts: CommitArtifacts, capsys: pytest.CaptureFixture[str]
) -> None:
    committer = _make_committer(tmp_path)
    recorder = _RunRecorder()

    def _clone(cmd: list[str]) -> bool:
        if cmd[:2] != ["git", "clone"]:
            return False
        _seed_clone(committer.local_path)
        return True

    recorder.add(_clone)
    recorder.add(_cmd_starts_with(["git", "branch"]), stdout="")
    recorder.add(lambda c: c[:2] == ["git", "rev-parse"], stdout="abc\n")

    with (
        patch("subprocess.run", recorder),
        patch("shutil.which", return_value=None),
    ):
        result = committer.commit_artifacts(artifacts, "inst", "r")

    assert result.pushed is True
    assert result.pr_url is None
    captured = capsys.readouterr()
    assert "gh` CLI not found" in captured.err
    # gh should never have been invoked.
    assert not any(c[0] == "gh" for c in recorder.calls)


def test_gh_pr_failure_returns_none_pr_url(
    tmp_path: Path, artifacts: CommitArtifacts, capsys: pytest.CaptureFixture[str]
) -> None:
    committer = _make_committer(tmp_path)
    recorder = _RunRecorder()

    def _clone(cmd: list[str]) -> bool:
        if cmd[:2] != ["git", "clone"]:
            return False
        _seed_clone(committer.local_path)
        return True

    recorder.add(_clone)
    recorder.add(_cmd_starts_with(["git", "branch"]), stdout="")
    recorder.add(_cmd_starts_with(["gh", "pr", "create"]), returncode=1, stderr="pull request failed")
    recorder.add(lambda c: c[:2] == ["git", "rev-parse"], stdout="abc\n")

    with (
        patch("subprocess.run", recorder),
        patch("shutil.which", return_value="/usr/local/bin/gh"),
    ):
        result = committer.commit_artifacts(artifacts, "inst", "r")

    assert result.pushed is True
    assert result.pr_url is None
    captured = capsys.readouterr()
    assert "gh pr create failed" in captured.err


def test_clone_failure_raises(tmp_path: Path, artifacts: CommitArtifacts) -> None:
    committer = _make_committer(tmp_path)
    recorder = _RunRecorder()
    recorder.add(_cmd_starts_with(["git", "clone"]), returncode=128, stderr="repo not found")
    with patch("subprocess.run", recorder), pytest.raises(GitCommitterError) as excinfo:
        committer.commit_artifacts(artifacts, "inst", "r")
    assert "git clone" in str(excinfo.value)
    assert "repo not found" in str(excinfo.value)


def test_cleanup_removes_tempdir() -> None:
    committer = GitCommitter(repo_url="https://github.com/example/repo.git")
    workdir = committer.workdir
    assert workdir.exists()
    committer.cleanup()
    assert not workdir.exists()


def test_cleanup_leaves_user_supplied_workdir(tmp_path: Path) -> None:
    workdir = tmp_path / "user_workdir"
    committer = GitCommitter(
        repo_url="https://github.com/example/repo.git",
        workdir=workdir,
    )
    committer.cleanup()
    assert workdir.exists()


def test_context_manager_cleans_up_on_exception() -> None:
    workdir_holder: dict[str, Path] = {}
    with (
        pytest.raises(RuntimeError),
        GitCommitter(repo_url="https://github.com/example/repo.git") as gc,
    ):
        workdir_holder["wd"] = gc.workdir
        assert gc.workdir.exists()
        raise RuntimeError("boom")
    assert not workdir_holder["wd"].exists()


def test_existing_clone_triggers_fetch_not_clone(
    tmp_path: Path, artifacts: CommitArtifacts
) -> None:
    committer = _make_committer(tmp_path)
    _seed_clone(committer.local_path)
    recorder = _RunRecorder()
    recorder.add(_cmd_starts_with(["git", "branch"]), stdout="")
    recorder.add(lambda c: c[:2] == ["git", "rev-parse"], stdout="abc\n")

    with (
        patch("subprocess.run", recorder),
        patch("shutil.which", return_value=None),
    ):
        committer.commit_artifacts(artifacts, "inst", "r")

    cmds = [tuple(c[:2]) for c in recorder.calls]
    assert ("git", "fetch") in cmds
    assert ("git", "clone") not in cmds


def test_artifacts_copied_into_optimaze_subdir(
    tmp_path: Path, artifacts: CommitArtifacts
) -> None:
    committer = _make_committer(tmp_path)
    _seed_clone(committer.local_path)
    extra_src = tmp_path / "diff.patch"
    extra_src.write_text("diff content")
    artifacts.formulation_diff = extra_src
    extra2 = tmp_path / "notes.txt"
    extra2.write_text("notes")
    artifacts.extra_files = {extra2: Path("subdir/notes.txt")}

    dest = committer.local_path / ".optimaze" / "miplib-air05"
    committer._copy_artifacts(artifacts, dest)

    assert (dest / "best_config.json").exists()
    assert (dest / "tuning_report.md").exists()
    assert (dest / "trials.jsonl").exists()
    assert (dest / "diff.patch").read_text() == "diff content"
    assert (dest / "subdir" / "notes.txt").read_text() == "notes"
