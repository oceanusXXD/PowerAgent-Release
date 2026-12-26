"""Runtime controllers for declarative BO and Sentaurus operations."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .assembler import (
    ConfigAssemblyResult,
    assemble_bo_configuration,
    assemble_tcad_project,
)


@dataclass
class CommandResult:
    """Bounded subprocess result returned to the agent."""

    ok: bool
    command: list[str] = field(default_factory=list)
    returncode: int | None = None
    stdout: str = ""
    stderr: str = ""
    artifacts: list[str] = field(default_factory=list)
    error: str | None = None


def _materialize(
    root: Path,
    assembly: ConfigAssemblyResult,
    *,
    overwrite: bool,
) -> list[Path]:
    if not assembly.ok:
        raise ValueError("; ".join(assembly.errors))
    root.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for relative_name, content in assembly.files.items():
        target = (root / relative_name).resolve()
        if target.parent != root.resolve():
            raise ValueError(f"artifact escapes output directory: {relative_name}")
        if target.exists() and not overwrite:
            raise FileExistsError(f"artifact already exists: {target}")
        target.write_text(content, encoding="utf-8")
        written.append(target)
    return written


def _run(
    command: Sequence[str],
    *,
    cwd: Path,
    timeout: int,
    env: Mapping[str, str] | None = None,
    stdin_text: str | None = None,
) -> CommandResult:
    normalized = [str(part) for part in command]
    try:
        completed = subprocess.run(
            normalized,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            input=stdin_text,
            timeout=max(1, int(timeout)),
            check=False,
            env=None if env is None else dict(env),
        )
    except subprocess.TimeoutExpired as exc:
        return CommandResult(
            ok=False,
            command=normalized,
            stdout=exc.stdout or "",
            stderr=exc.stderr or "",
            error=f"timeout_after_{timeout}s",
        )
    except OSError as exc:
        return CommandResult(
            ok=False,
            command=normalized,
            error=f"{type(exc).__name__}:{exc}",
        )
    return CommandResult(
        ok=completed.returncode == 0,
        command=normalized,
        returncode=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
        error=None if completed.returncode == 0 else "process_failed",
    )


class BOController:
    """Materialize static BO configuration and invoke one fixed BO runner."""

    def __init__(
        self,
        project_dir: str | Path,
        runner_path: str | Path,
        *,
        python_executable: str | Path = sys.executable,
    ) -> None:
        self.project_dir = Path(project_dir).expanduser().resolve()
        self.runner_path = Path(runner_path).expanduser().resolve()
        self.python_executable = str(python_executable)

    def configure(
        self,
        spec: Mapping[str, Any],
        *,
        overwrite: bool = False,
    ) -> list[Path]:
        """Write config_parameters.py and config_features.py."""
        assembly = assemble_bo_configuration(spec)
        return _materialize(
            self.project_dir,
            assembly,
            overwrite=overwrite,
        )

    def run(self, *, timeout: int = 3600) -> CommandResult:
        """Run the mature BO entrypoint with the bound project."""
        required = ("gtree.dat", "config_parameters.py", "config_features.py")
        missing = [
            name for name in required if not (self.project_dir / name).is_file()
        ]
        if missing:
            return CommandResult(
                ok=False,
                error=f"missing_project_files:{','.join(missing)}",
            )
        if not self.runner_path.is_file():
            return CommandResult(
                ok=False,
                error=f"bo_runner_not_found:{self.runner_path}",
            )
        command = [
            self.python_executable,
            str(self.runner_path),
            "--project",
            str(self.project_dir),
        ]
        return _run(command, cwd=self.runner_path.parent, timeout=timeout)


def resolve_sentaurus_python(configured: str | Path | None = None) -> Path:
    """Resolve one Sentaurus interpreter path, never a shell command."""
    env_value = os.environ.get("POWERAGENT_SENTAURUS_EXECUTABLE", "").strip()
    raw = env_value or ("" if configured is None else str(configured).strip())
    if not raw:
        raise ValueError(
            "POWERAGENT_SENTAURUS_EXECUTABLE must name one Sentaurus Python executable"
        )
    if any(character.isspace() for character in raw):
        raise ValueError("sentaurus_python_must_be_one_executable")
    return Path(raw).expanduser()


class SentaurusController:
    """Render SWB projects and drive them through the JSON Sentaurus bridge."""

    def __init__(
        self,
        *,
        sentaurus_python: str | Path | None = None,
        bridge_path: str | Path | None = None,
        doe_bridge_path: str | Path | None = None,
        poll_interval_seconds: int = 10,
    ) -> None:
        self.sentaurus_python = (
            None if sentaurus_python in (None, "") else str(sentaurus_python)
        )
        code_root = Path(__file__).resolve().parents[2]
        self.bridge_path = (
            Path(bridge_path).expanduser().resolve()
            if bridge_path is not None
            else (code_root / "scripts" / "sentaurus_bridge.py").resolve()
        )
        self.doe_bridge_path = (
            Path(doe_bridge_path).expanduser().resolve()
            if doe_bridge_path is not None
            else Path(__file__).with_name("sentaurus_doe_bridge.py").resolve()
        )
        self.poll_interval_seconds = max(1, int(poll_interval_seconds))

    def python_executable(self) -> Path:
        return resolve_sentaurus_python(self.sentaurus_python)

    def materialize_project_script(
        self,
        spec: Mapping[str, Any],
        *,
        output_dir: str | Path | None = None,
        overwrite: bool = False,
    ) -> Path:
        """Render the deterministic swbpy2 project-creation bridge."""
        assembly = assemble_tcad_project(spec)
        target = Path(str(spec["target_project_dir"])).expanduser().resolve()
        root = (
            Path(output_dir).expanduser().resolve()
            if output_dir is not None
            else target.parent
        )
        return _materialize(root, assembly, overwrite=overwrite)[0]

    def create_project(
        self,
        spec: Mapping[str, Any],
        *,
        execute: bool = False,
        overwrite_script: bool = False,
        timeout: int = 300,
    ) -> CommandResult:
        """Render a project script and optionally execute it."""
        script = self.materialize_project_script(
            spec,
            overwrite=overwrite_script,
        )
        python_executable: Path | None
        try:
            python_executable = self.python_executable()
        except ValueError as error:
            python_executable = None
            if execute:
                return CommandResult(
                    ok=False,
                    artifacts=[str(script)],
                    error=str(error),
                )
        command = (
            [str(python_executable), str(script)]
            if python_executable is not None
            else []
        )
        if not execute:
            return CommandResult(
                ok=True,
                command=command,
                artifacts=[str(script)],
            )
        if not python_executable.is_file():
            return CommandResult(
                ok=False,
                command=command,
                artifacts=[str(script)],
                error=f"sentaurus_python_not_found:{python_executable}",
            )
        result = _run(command, cwd=script.parent, timeout=timeout)
        result.artifacts.append(str(script))
        return result

    def run_nodes(
        self,
        project_dir: str | Path,
        node_ids: Sequence[int],
        *,
        interval: int = 10,
        timeout: int = 3600,
    ) -> CommandResult:
        """Preprocess, submit, and poll nodes through the JSON bridge."""
        project = Path(project_dir).expanduser().resolve()
        nodes = sorted({int(node) for node in node_ids})
        if not nodes:
            return CommandResult(ok=False, error="node_ids_must_be_non_empty")
        if not (project / "gtree.dat").is_file():
            return CommandResult(
                ok=False,
                error=f"not_a_sentaurus_project:{project}",
            )
        request = {"projectPath": str(project), "nodeIds": nodes}
        prepared = self.call_bridge(
            "preprocess",
            request,
            project=project,
            timeout=min(int(timeout), 3600),
        )
        if not prepared.ok:
            return prepared
        submitted = self.call_bridge(
            "submit",
            request,
            project=project,
            timeout=min(int(timeout), 600),
        )
        if not submitted.ok:
            return submitted
        return self._poll_nodes(
            project,
            nodes,
            interval=interval,
            timeout=timeout,
        )

    def call_bridge(
        self,
        subcommand: str,
        request: Mapping[str, Any],
        *,
        project: Path,
        timeout: int,
    ) -> CommandResult:
        """Run one plugin-style bridge request and return its JSON response."""
        try:
            python_executable = self.python_executable()
        except ValueError as error:
            return CommandResult(ok=False, error=str(error))
        if not python_executable.is_file():
            return CommandResult(
                ok=False,
                error=f"sentaurus_python_not_found:{python_executable}",
            )
        if not self.bridge_path.is_file():
            return CommandResult(
                ok=False,
                error=f"sentaurus_bridge_not_found:{self.bridge_path}",
            )
        allowed_root = str(project.parent)
        command = [
            str(python_executable),
            str(self.bridge_path),
            subcommand,
            "--allowed-root",
            allowed_root,
            "--request-stdin",
        ]
        env = os.environ.copy()
        configured_roots = [
            item
            for item in env.get("POWERAGENT_SENTAURUS_ALLOWED_ROOTS", "").split(os.pathsep)
            if item.strip()
        ]
        env["POWERAGENT_SENTAURUS_ALLOWED_ROOTS"] = os.pathsep.join(
            [allowed_root, *configured_roots]
        )
        result = _run(
            command,
            cwd=project,
            timeout=timeout,
            env=env,
            stdin_text=json.dumps(dict(request), separators=(",", ":")),
        )
        if result.returncode not in (0, None) and not result.stdout.strip():
            return result
        try:
            payload = json.loads(result.stdout)
        except json.JSONDecodeError:
            result.ok = False
            result.error = "sentaurus_bridge_response_must_be_json"
            return result
        if not isinstance(payload, dict):
            result.ok = False
            result.error = "sentaurus_bridge_response_must_be_object"
            return result
        result.stdout = json.dumps(payload, ensure_ascii=False)
        diagnostics = payload.get("diagnostics") or []
        result.ok = payload.get("ok") is True and payload.get("schemaVersion") == (
            "poweragent.sentaurus-bridge/v1"
        )
        if not result.ok:
            detail = "; ".join(str(item) for item in diagnostics) or result.stderr
            result.error = detail or "sentaurus_bridge_failed"
        return result

    def _poll_nodes(
        self,
        project: Path,
        nodes: Sequence[int],
        *,
        interval: int,
        timeout: int,
    ) -> CommandResult:
        deadline = time.monotonic() + max(1, int(timeout))
        pause = max(1, int(interval))
        last = CommandResult(ok=False, error="sentaurus_node_poll_did_not_start")
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                last.ok = False
                last.error = f"timeout_after_{timeout}s"
                return last
            last = self.call_bridge(
                "inspect",
                {
                    "projectPath": str(project),
                    "view": "nodes",
                    "nodeIds": list(nodes),
                },
                project=project,
                timeout=max(1, int(remaining)),
            )
            if not last.ok:
                return last
            payload = json.loads(last.stdout)
            records = payload.get("nodes")
            if not isinstance(records, list):
                last.ok = False
                last.error = "sentaurus_inspect_nodes_missing"
                return last
            statuses = {
                int(item["id"]): str(item.get("status", "")).lower()
                for item in records
                if isinstance(item, Mapping) and "id" in item
            }
            if any(status in {"failed", "aborted"} for status in statuses.values()):
                last.ok = False
                last.error = "sentaurus_node_failed:" + ",".join(
                    f"{node}={statuses[node]}" for node in nodes if node in statuses
                )
                return last
            if set(statuses) >= set(nodes) and all(
                statuses[node] == "done" for node in nodes
            ):
                return last
            time.sleep(min(pause, max(0.0, deadline - time.monotonic())))

    def add_parameter_combination(
        self,
        project_dir: str | Path,
        parameters: Mapping[str, Any],
        *,
        timeout: int = 300,
    ) -> CommandResult:
        """Add one complete DOE path and report its matching leaf nodes."""
        project = Path(project_dir).expanduser().resolve()
        if not parameters:
            return CommandResult(ok=False, error="parameters_must_be_non_empty")
        if not (project / "gtree.dat").is_file():
            return CommandResult(
                ok=False,
                error=f"not_a_sentaurus_project:{project}",
            )
        try:
            python_executable = self.python_executable()
        except ValueError as error:
            return CommandResult(ok=False, error=str(error))
        if not python_executable.is_file():
            return CommandResult(
                ok=False,
                error=f"sentaurus_python_not_found:{python_executable}",
            )
        if not self.doe_bridge_path.is_file():
            return CommandResult(
                ok=False,
                error=f"sentaurus_doe_bridge_not_found:{self.doe_bridge_path}",
            )
        allowed_root = str(project.parent)
        env = os.environ.copy()
        configured_roots = [
            item
            for item in env.get("POWERAGENT_SENTAURUS_ALLOWED_ROOTS", "").split(os.pathsep)
            if item.strip()
        ]
        env["POWERAGENT_SENTAURUS_ALLOWED_ROOTS"] = os.pathsep.join(
            [allowed_root, *configured_roots]
        )
        command = [
            str(python_executable),
            str(self.doe_bridge_path),
            "--project",
            str(project),
            "--parameters-json",
            json.dumps(dict(parameters), separators=(",", ":")),
        ]
        return _run(command, cwd=project, timeout=timeout, env=env)
