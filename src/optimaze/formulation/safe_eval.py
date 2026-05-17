"""Sandboxed execution of a Python Gurobi model for smoke-testing rewrites."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path

_METRICS_INSTRUMENTATION = textwrap.dedent(
    """
    # --- optimaze metrics instrumentation (injected) ---
    import json as _optimaze_json
    import sys as _optimaze_sys

    try:
        import gurobipy as _optimaze_gp
        _optimaze_orig_optimize = _optimaze_gp.Model.optimize

        def _optimaze_patched_optimize(self, *args, **kwargs):
            _result = _optimaze_orig_optimize(self, *args, **kwargs)
            try:
                _objective = None
                try:
                    _objective = float(self.ObjVal)
                except Exception:
                    _objective = None
                _runtime = None
                try:
                    _runtime = float(self.Runtime)
                except Exception:
                    _runtime = None
                _gap = None
                try:
                    _gap = float(self.MIPGap)
                except Exception:
                    _gap = None
                _nodes = None
                try:
                    _nodes = int(self.NodeCount)
                except Exception:
                    _nodes = None
                _status = None
                try:
                    _status = int(self.Status)
                except Exception:
                    _status = None
                _optimaze_payload = {
                    "__optimaze_metrics__": True,
                    "objective": _objective,
                    "runtime": _runtime,
                    "gap": _gap,
                    "nodes": _nodes,
                    "status": _status,
                }
                _optimaze_sys.stdout.write(_optimaze_json.dumps(_optimaze_payload) + "\\n")
                _optimaze_sys.stdout.flush()
            except Exception:
                pass
            return _result

        _optimaze_gp.Model.optimize = _optimaze_patched_optimize
    except Exception:
        pass
    # --- end optimaze instrumentation ---
    """
).strip("\n")


@dataclass
class SafeEvalResult:
    success: bool
    error: str | None
    runtime_s: float
    model_loaded: bool
    objective: float | None
    log_output: str
    gap: float | None = None
    nodes: int | None = None
    status: int | None = None


def _set_unix_rlimits() -> None:  # pragma: no cover - exercised in subprocess only
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (2 * 1024 * 1024 * 1024,) * 2)
        resource.setrlimit(resource.RLIMIT_CPU, (300, 300))
    except Exception:
        pass


_PREEXEC = _set_unix_rlimits if sys.platform != "win32" else None


def _has_traceback(stderr: str) -> bool:
    return "Traceback (most recent call last)" in stderr


def _run_subprocess(
    script_path: Path,
    timeout_s: float,
    cwd: Path,
) -> tuple[int | None, str, str, bool, float]:
    start = time.perf_counter()
    timed_out = False
    rc: int | None
    try:
        proc = subprocess.run(
            [sys.executable, str(script_path)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            cwd=str(cwd),
            preexec_fn=_PREEXEC,
            check=False,
        )
        rc = proc.returncode
        stdout = proc.stdout
        stderr = proc.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        rc = None
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
    runtime_s = time.perf_counter() - start
    return rc, stdout, stderr, timed_out, runtime_s


def _write_source(source: str, workdir: Path, prefix: str = "") -> Path:
    script_path = workdir / "model_under_test.py"
    if prefix:
        script_path.write_text(prefix + "\n" + source, encoding="utf-8")
    else:
        script_path.write_text(source, encoding="utf-8")
    return script_path


def _model_loaded_heuristic(stdout: str, stderr: str, has_tb: bool) -> bool:
    if has_tb:
        return False
    if "Set parameter" in stdout or "Set parameter" in stderr:
        return True
    return True


def smoke_eval(
    source: str,
    timeout_s: float = 30.0,
    workdir: Path | None = None,
) -> SafeEvalResult:
    """Run ``source`` in a subprocess; return success/failure with captured logs."""
    if workdir is None:
        ctx = tempfile.TemporaryDirectory()
        workdir = Path(ctx.name)
        cleanup = ctx.cleanup
    else:
        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        cleanup = None

    try:
        script_path = _write_source(source, workdir)
        rc, stdout, stderr, timed_out, runtime_s = _run_subprocess(
            script_path, timeout_s, workdir
        )
        log_output = stdout + stderr
        if timed_out:
            return SafeEvalResult(
                success=False,
                error=f"timeout after {timeout_s}s",
                runtime_s=runtime_s,
                model_loaded=False,
                objective=None,
                log_output=log_output,
            )
        has_tb = _has_traceback(stderr)
        success = rc == 0 and not has_tb
        error: str | None = None
        if not success:
            if has_tb:
                error = stderr.strip().splitlines()[-1] if stderr.strip() else "traceback"
            else:
                error = f"exit code {rc}"
        return SafeEvalResult(
            success=success,
            error=error,
            runtime_s=runtime_s,
            model_loaded=_model_loaded_heuristic(stdout, stderr, has_tb),
            objective=None,
            log_output=log_output,
        )
    finally:
        if cleanup is not None:
            cleanup()


_METRICS_LINE_RE = re.compile(r"\{[^{}]*__optimaze_metrics__[^{}]*\}")


def _parse_metrics(stdout: str) -> dict | None:
    matches = _METRICS_LINE_RE.findall(stdout)
    if not matches:
        for line in reversed(stdout.splitlines()):
            line = line.strip()
            if not line.startswith("{") or not line.endswith("}"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and "objective" in obj:
                return obj
        return None
    try:
        obj = json.loads(matches[-1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def run_for_metrics(
    source: str,
    timeout_s: float = 120.0,
    workdir: Path | None = None,
) -> SafeEvalResult:
    """Run ``source`` and extract a JSON metrics line emitted at end of solve."""
    if workdir is None:
        ctx = tempfile.TemporaryDirectory()
        workdir = Path(ctx.name)
        cleanup = ctx.cleanup
    else:
        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        cleanup = None

    try:
        script_path = _write_source(source, workdir, prefix=_METRICS_INSTRUMENTATION)
        rc, stdout, stderr, timed_out, runtime_s = _run_subprocess(
            script_path, timeout_s, workdir
        )
        log_output = stdout + stderr
        if timed_out:
            return SafeEvalResult(
                success=False,
                error=f"timeout after {timeout_s}s",
                runtime_s=runtime_s,
                model_loaded=False,
                objective=None,
                log_output=log_output,
            )
        has_tb = _has_traceback(stderr)
        success = rc == 0 and not has_tb
        error: str | None = None
        if not success:
            if has_tb:
                error = stderr.strip().splitlines()[-1] if stderr.strip() else "traceback"
            else:
                error = f"exit code {rc}"

        metrics = _parse_metrics(stdout)
        objective = None
        gap = None
        nodes = None
        status = None
        if metrics is not None:
            obj = metrics.get("objective")
            objective = float(obj) if isinstance(obj, (int, float)) else None
            g = metrics.get("gap")
            gap = float(g) if isinstance(g, (int, float)) else None
            n = metrics.get("nodes")
            nodes = int(n) if isinstance(n, (int, float)) else None
            s = metrics.get("status")
            status = int(s) if isinstance(s, (int, float)) else None

        return SafeEvalResult(
            success=success,
            error=error,
            runtime_s=runtime_s,
            model_loaded=_model_loaded_heuristic(stdout, stderr, has_tb),
            objective=objective,
            log_output=log_output,
            gap=gap,
            nodes=nodes,
            status=status,
        )
    finally:
        if cleanup is not None:
            cleanup()


__all__ = ["SafeEvalResult", "run_for_metrics", "smoke_eval"]
