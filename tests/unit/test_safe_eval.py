"""Unit tests for the formulation safe-eval sandbox."""

from __future__ import annotations

from pathlib import Path

from optimaze.formulation.safe_eval import run_for_metrics, smoke_eval


def test_smoke_eval_valid_script(tmp_path: Path) -> None:
    result = smoke_eval("print('hi')\n", timeout_s=10.0, workdir=tmp_path)
    assert result.success is True
    assert result.error is None
    assert "hi" in result.log_output
    assert result.model_loaded is True


def test_smoke_eval_invalid_syntax(tmp_path: Path) -> None:
    result = smoke_eval("this is not valid python:::\n", timeout_s=10.0, workdir=tmp_path)
    assert result.success is False
    assert result.error is not None


def test_smoke_eval_timeout(tmp_path: Path) -> None:
    source = "import time\ntime.sleep(60)\n"
    result = smoke_eval(source, timeout_s=1.0, workdir=tmp_path)
    assert result.success is False
    assert result.error is not None
    assert "timeout" in result.error.lower()


def test_smoke_eval_traceback_in_stderr(tmp_path: Path) -> None:
    source = "raise RuntimeError('boom')\n"
    result = smoke_eval(source, timeout_s=10.0, workdir=tmp_path)
    assert result.success is False
    assert result.error is not None


def test_run_for_metrics_with_json_line(tmp_path: Path) -> None:
    source = (
        "import json\n"
        "print(json.dumps({'__optimaze_metrics__': True, "
        "'objective': 12.5, 'runtime': 0.42, 'gap': 0.0, "
        "'nodes': 17, 'status': 2}))\n"
    )
    result = run_for_metrics(source, timeout_s=10.0, workdir=tmp_path)
    assert result.success is True
    assert result.objective == 12.5
    assert result.gap == 0.0
    assert result.nodes == 17
    assert result.status == 2


def test_run_for_metrics_without_metrics_line(tmp_path: Path) -> None:
    source = "print('no metrics here')\n"
    result = run_for_metrics(source, timeout_s=10.0, workdir=tmp_path)
    assert result.success is True
    assert result.objective is None
    assert result.gap is None


def test_subprocess_gets_clean_tempdir(tmp_path: Path) -> None:
    source = (
        "import os\n"
        "print('CWD:', os.getcwd())\n"
        "print('ENTRIES:', sorted(e for e in os.listdir('.') if not e.startswith('.')))\n"
    )
    result = smoke_eval(source, timeout_s=10.0, workdir=tmp_path)
    assert result.success is True
    assert "model_under_test.py" in result.log_output
