#!/usr/bin/env python3
"""Thin production Bridge for the PowerAgent Sentaurus plugin.

Run with ``sentaurus-python`` (or another interpreter that can import swbpy2).
The process accepts one JSON request and emits exactly one JSON response.  It is
deliberately not an installer, license probe, SSH client, workflow engine, or
long-running monitor.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import csv
import contextlib
import io
import importlib.util
import itertools
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA = "poweragent.sentaurus-bridge/v1"
BRIDGE_VERSION = "0.12.0"
RESULTS_CONTRACT = "poweragent.sentaurus-results/v2"
MAX_ITEMS = 512
MAX_POINTS = 1_000
MAX_JSON_CHARS = 60_000
MAX_DIAGNOSTICS = 20
MAX_TABLE_BYTES = 8_000_000
RESULT_SUFFIXES = {".plt", ".tdr"}
KNOWN_OUTPUT_SUFFIXES = RESULT_SUFFIXES | {".log", ".out", ".err", ".png", ".csv", ".svg", ".pdf"}
NODE_TOKEN = re.compile(r"(?:^|[^0-9])n([0-9]+)(?:[^0-9]|$)", re.IGNORECASE)
SPP_ERROR = re.compile(r"ERROR:\s*(.+)", re.IGNORECASE)
SPP_NODE = re.compile(r"at node n?(\d+)", re.IGNORECASE)
SVISUAL_QUANTITIES = {
    "ElectricField": "Abs(ElectricField-V)",
    "eDensity": "eDensity",
    "hDensity": "hDensity",
    "eCurrentDensity": "Abs(eCurrentDensity)",
    "hCurrentDensity": "Abs(hCurrentDensity)",
    "ElectrostaticPotential": "ElectrostaticPotential",
    "ImpactIonization": "ImpactIonization",
    "DopingConcentration": "DopingConcentration",
}
COORDINATE_FIELDS = {"X", "Y", "Z"}
QUANTITY_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_:+./(),-]*$")


class BridgeError(RuntimeError):
    """A bounded, user-actionable Bridge failure."""


class ResultCollectionError(BridgeError):
    """A bounded result exceeded the Bridge collection contract."""


def response(ok: bool, diagnostics: list[str] | None = None, **values: Any) -> dict[str, Any]:
    return {
        "schemaVersion": SCHEMA,
        "bridgeVersion": BRIDGE_VERSION,
        "resultsContract": RESULTS_CONTRACT,
        "ok": bool(ok),
        "diagnostics": [str(item)[:1000] for item in (diagnostics or [])[:MAX_DIAGNOSTICS]],
        **values,
    }


def write_operation_log(project: Path, operation: str, content: str) -> str | None:
    if not content:
        return None
    try:
        configured = os.environ.get("POWERAGENT_SENTAURUS_LOG_ROOT")
        root = Path(configured).expanduser().resolve() if configured else project / ".poweragent" / "sentaurus-bridge"
        root.mkdir(parents=True, exist_ok=True)
        target = root / f"{operation}.latest.log"
        target.write_text(content, encoding="utf-8", errors="replace")
        return str(target)
    except OSError:
        return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PowerAgent Sentaurus JSON Bridge")
    parser.add_argument("subcommand", choices=["status", "probe", "browse", "table", "inspect",  "preprocess", "submit", "results", "doe-add", "doe-edit", "resolve-run"])
    parser.add_argument("--allowed-root", action="append", default=[])
    request = parser.add_mutually_exclusive_group(required=True)
    request.add_argument("--request-json")
    request.add_argument("--request-stdin", action="store_true")
    return parser.parse_args()


def allowed_project(raw: Any) -> Path:
    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
        raise BridgeError("projectPath must be a non-empty path")
    configured = os.environ.get("POWERAGENT_SENTAURUS_ALLOWED_ROOTS", "")
    roots = [Path(item).expanduser().resolve() for item in configured.split(os.pathsep) if item.strip()]
    if not roots:
        raise BridgeError("POWERAGENT_SENTAURUS_ALLOWED_ROOTS is required for project operations")
    project = Path(raw).expanduser().resolve()
    if not any(project == root or project.is_relative_to(root) for root in roots):
        raise BridgeError("projectPath is outside POWERAGENT_SENTAURUS_ALLOWED_ROOTS")
    if not project.is_dir():
        raise BridgeError(f"projectPath does not exist: {project}")
    if not (project / "gtree.dat").is_file():
        raise BridgeError(f"not a Sentaurus Workbench project (missing gtree.dat): {project}")
    return project


def browse(request: dict[str, Any]) -> dict[str, Any]:
    raw_root = request.get("rootPath", os.environ.get("STDB"))
    if raw_root is None or raw_root == "":
        raise BridgeError("missing project browser root: configure rootPath or STDB in the Bridge environment")
    if not isinstance(raw_root, str) or not raw_root.strip() or "\x00" in raw_root:
        raise BridgeError("rootPath must be a non-empty path")
    root = Path(raw_root).expanduser().resolve()
    if not root.is_dir():
        raise BridgeError(f"project browser root is not an existing directory: {root}")
    raw_path = request.get("path", str(root))
    if not isinstance(raw_path, str) or not raw_path.strip() or "\x00" in raw_path:
        raise BridgeError("path must be a non-empty path")
    path = Path(raw_path).expanduser()
    path = (path if path.is_absolute() else root / path).resolve()
    if not path.is_relative_to(root):
        raise BridgeError("project browser path is outside rootPath")
    if not path.is_dir():
        raise BridgeError(f"project browser path is not an existing directory: {path}")

    def has_marker(directory: Path, name: str) -> bool:
        marker = (directory / name).resolve()
        return marker.is_relative_to(root) and marker.is_file()

    recursive = request.get("recursive") is True
    depth = request.get("depth")
    if depth is not None and (type(depth) is not int or depth < 1):
        raise BridgeError("depth must be a positive integer")
    directories: dict[str, Any] = {}
    active: set[Path] = set()

    def scan(directory: Path, remaining: int | None) -> dict[str, Any]:
        key = str(directory)
        if key in directories:
            return directories[key]
        listing: dict[str, Any] = {"path": key, "project": has_marker(directory, "gtree.dat"), "entries": []}
        directories[key] = listing
        # 工程始终是叶节点；预读只遍历普通目录，不进入仿真产物。
        if listing["project"]:
            return listing
        active.add(directory)
        try:
            seen: set[Path] = set()
            with os.scandir(directory) as children:
                folders = sorted((child for child in children if child.is_dir()), key=lambda item: (item.name.casefold(), item.name))
            for child in folders:
                resolved = Path(child.path).resolve()
                # 真实路径限制范围；排除指向当前祖先的链接，防止树中出现循环。
                if not resolved.is_relative_to(root) or resolved in active or resolved in seen:
                    continue
                seen.add(resolved)
                entry = {"name": child.name, "path": str(resolved),
                         "project": has_marker(resolved, "gtree.dat"),
                         "hasProjectMarker": has_marker(resolved, ".project")}
                listing["entries"].append(entry)
                if len(listing["entries"]) > MAX_ITEMS:
                    raise BridgeError(f"project browser directory exceeds Bridge limit ({MAX_ITEMS}): {directory}")
            # 先完成本层检查，避免在超限目录中展开大量最终无法展示的子树。
            if recursive and (remaining is None or remaining > 1):
                for entry in listing["entries"]:
                    scan(Path(entry["path"]), None if remaining is None else remaining - 1)
        except (OSError, BridgeError) as error:
            if directory == path:
                raise
            # 不完整的子目录明确显示错误，不能把已读的一部分伪装成完整列表。
            listing["entries"] = []
            listing["error"] = str(error)
        finally:
            active.remove(directory)
        return listing

    listing = scan(path, depth)
    # 整棵树含重复的路径前缀，压缩传输以保留完整内容和既有传输上限。
    archive = base64.b64encode(gzip.compress(json.dumps(directories, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))).decode("ascii") if recursive else None
    return response(
        True, rootPath=str(root), **listing, **({"directoryArchive": archive} if recursive else {}),
        updatedAt=datetime.now(timezone.utc).isoformat(),
    )


def table(request: dict[str, Any]) -> dict[str, Any]:
    project = allowed_project(request.get("projectPath"))
    from swbpy2.core.TreePool import TreePool
    from swbpy2.core.core import StepType_SPLIT_STEP, extractDerivedPtr
    from swbutils.common.swbutils_common import TclObject

    # 高层 Gtree 的元数据对象会在析构时保存；只读表只使用官方底层对象。
    pool = TreePool()
    pool.New(str(project))
    tree = pool.Lookup(str(project))
    try:
        tree.SetTclInterp(TclObject.Instance().GetInterp())
        tree.Load("")
        tree.LoadVars("")
        tools: list[dict[str, Any]] = []
        flow = tree.GetFlow()
        for label in tree.AllTools():
            tool_step = flow.LookupToolStep(label)
            tools.append({"label": str(label), "type": str(tool_step.GetDBTool() or tool_step.GetTool()), "columns": []})
        tools_by_label = {tool["label"]: tool for tool in tools}
        for index in range(tree.NbSteps()):
            step = flow.GetStep(index)
            param = str(extractDerivedPtr(step).GetPname()) if step.GetStepType() == StepType_SPLIT_STEP else ""
            tools_by_label[str(tree.StepTool(index))]["columns"].append({"id": str(index), "param": param})
        columns = [column for tool in tools for column in tool["columns"]]
        column_indices = {column["id"]: index for index, column in enumerate(columns)}
        node_objects = {int(node): tree.FindNodeExt(int(node)) for node in tree.AllNodes()}
        statuses: dict[int, str] = {}
        files: list[dict[str, Any]] = []

        def scan(directory: Path, read_status: bool = True) -> None:
            with os.scandir(directory) as entries:
                for entry in entries:
                    suffix = Path(entry.name).suffix.lower()
                    if suffix not in KNOWN_OUTPUT_SUFFIXES | {".sta"} or not entry.is_file():
                        continue
                    match = NODE_TOKEN.search(entry.name)
                    if match is None or int(match.group(1)) not in node_objects:
                        continue
                    path = Path(entry.path).resolve()
                    if not path.is_relative_to(project):
                        continue
                    node = int(match.group(1))
                    if suffix == ".sta":
                        if not read_status:
                            continue
                        # 与官方 NodeData 相同，只读已存在的状态文件，不触发状态重建。
                        with path.open(encoding="utf-8") as source:
                            parts = source.readline().split("|")
                        if len(parts) < 3 or not parts[2].strip():
                            raise BridgeError(f"invalid SWB node status file: {path}")
                        if node in statuses:
                            raise BridgeError(f"ambiguous SWB status files for node {node}")
                        statuses[node] = normalize_status(parts[2])
                    else:
                        files.append({"nodeId": node, "name": entry.name, "path": str(path)})

        hierarchical = tree.ProjectMetadata().IsHierarchical()
        scan(project, read_status=not hierarchical)
        if hierarchical:
            # 层次工程的节点产物仍须位于被授权工程内部。
            for node in node_objects:
                directory = (project / "results" / "nodes" / str(node)).resolve()
                if directory.is_relative_to(project) and directory.is_dir():
                    scan(directory)
        records = []
        valid_statuses = {"none", "queued", "ready", "pending", "running", "done", "failed", "aborted", "virtual", "pruned", "folded"}
        for node, obj in node_objects.items():
            virtual = bool(obj.IsVirtual())
            status = "pruned" if obj.IsPruned() else "folded" if obj.IsFolded("all") else "virtual" if virtual else statuses.get(node, "none")
            if status not in valid_statuses:
                raise BridgeError(f"unsupported SWB node status for node {node}: {status}")
            value = obj.Pvalue()
            records.append({"id": node, "columnId": str(obj.Step()), "value": value.GetValueAsString() if value is not None else "",
                            "status": status, "isVirtual": virtual})
        metric_names = [str(name) for name in tree.AllVarNames()]
        rows = []
        for leaf in tree.AllLeafNodes("all", True, False):
            leaf = int(leaf)
            node_ids: list[int | None] = [None] * len(columns)
            for node in [*(int(value) for value in tree.NodePath(leaf)), leaf]:
                node_ids[column_indices[str(node_objects[node].Step())]] = node
            values = []
            for name in metric_names:
                # 排除 #set 初始化占位值；保留变量声明，只呈现已经提取的结果。
                value, source, _node = tree.VarValueTuple(leaf, name, "extracted")
                values.append(str(value) if source != "declared" and value is not None and str(value) != "" else None)
            rows.append({"id": leaf, "nodeIds": node_ids, "metrics": values})
        payload = {"projectPath": str(project), "capturedAt": datetime.now(timezone.utc).isoformat(), "tools": tools,
                   "nodes": records, "rows": rows, "metrics": [{"name": name} for name in metric_names],
                   "files": sorted(files, key=lambda item: (item["nodeId"], item["name"]))}
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(encoded) > MAX_TABLE_BYTES:
            raise ResultCollectionError(f"status table exceeded {MAX_TABLE_BYTES} uncompressed bytes; no rows were truncated")
        return response(True, tableArchive=base64.b64encode(gzip.compress(encoded)).decode("ascii"))
    finally:
        pool.DeleteTree(str(project))


def find_spp() -> str | None:
    found = shutil.which("spp")
    if found:
        return found
    stroot, release = os.environ.get("STROOT"), os.environ.get("STRELEASE")
    if stroot and release:
        candidate = Path(stroot) / "tcad" / release / "linux64" / "bin" / "spp"
        if candidate.is_file():
            return str(candidate)
    return None


def find_svisual() -> str | None:
    configured = os.environ.get("POWERAGENT_SVISUAL_EXECUTABLE")
    discovered = configured or shutil.which("svisual")
    if not discovered:
        return None
    candidate = Path(discovered).expanduser()
    if not candidate.is_absolute() or not candidate.is_file():
        return None
    if os.name == "nt":
        executable_suffixes = {
            item.lower() for item in os.environ.get("PATHEXT", ".COM;.EXE;.BAT;.CMD").split(os.pathsep) if item
        }
        if candidate.suffix.lower() not in executable_suffixes:
            return None
    elif not os.access(candidate, os.X_OK):
        return None
    # Preserve the configured launcher path. Synopsys command symlinks dispatch
    # by argv[0]; resolving `bin/svisual` to `bin/GENERIC` selects the wrong tool.
    return str(candidate.absolute())


def run_svisual_batch(tcl_path: str, timeout: int = 180) -> subprocess.CompletedProcess[str]:
    svisual = find_svisual()
    if not svisual:
        raise FileNotFoundError("svisual not found; configure POWERAGENT_SVISUAL_EXECUTABLE with an absolute executable launcher path")
    return subprocess.run(
        [svisual, "-b", tcl_path], capture_output=True, text=True,
        env=os.environ.copy(), timeout=timeout, check=False,
    )


def python_command(*arguments: str) -> str:
    args = [sys.executable, *arguments]
    if os.name == "nt":
        return "& " + " ".join("'" + value.replace("'", "''") + "'" for value in args)
    return shlex.join(args)


def plotting_install_command() -> str:
    requirements = Path(__file__).resolve().parent / "requirements-plotting.txt"
    if not requirements.is_file():
        requirements = Path(__file__).resolve().parents[1] / "requirements-plotting.txt"
    return python_command("-m", "pip", "install", "-r", str(requirements))


def require_matplotlib() -> None:
    if importlib.util.find_spec("matplotlib") is None:
        raise BridgeError(f"Bridge Python 缺少 matplotlib；仅在当前 Bridge 解释器中执行：{plotting_install_command()}。也可在 设置 → Sentaurus 环境 修改 Bridge Python。")


def plotting_environment() -> dict[str, Any]:
    pip_available = importlib.util.find_spec("pip") is not None
    pip_help = ""
    if not pip_available:
        if importlib.util.find_spec("ensurepip") is not None:
            command = python_command("-m", "ensurepip", "--upgrade")
            pip_help = f"当前 Bridge Python 缺少 pip，请先执行：{command}"
        else:
            pip_help = "当前 Bridge Python 缺少 pip 和 ensurepip，请通过该解释器的安装方式补齐 pip，或在设置中选择已具备绘图依赖的 Bridge Python。"
    try:
        result = subprocess.run(
            [sys.executable, str(Path(__file__).with_name("plotting_probe.py"))],
            capture_output=True, text=True, timeout=15, check=False,
        )
        available = result.returncode == 0
        info = json.loads(result.stdout) if available else {}
        failure = result.stderr.strip().splitlines()[-1:] if not available else []
    except (OSError, subprocess.TimeoutExpired) as error:
        available, info, failure = False, {}, [str(error)]
    return {"matplotlibAvailable": available, "matplotlibVersion": info.get("version"),
            "plottingPython": sys.executable, "plottingInstallCommand": plotting_install_command(), "plottingPipHelp": pip_help,
            "plottingDiagnostics": [] if available else [
                "当前 Bridge Python 无法生成 PNG，请仅在该解释器安装 requirements-plotting.txt，或在 设置 → Sentaurus 环境 修改 Bridge Python。",
                *failure,
            ]}


def import_swbpy2():
    try:
        import swbpy2  # type: ignore
    except ImportError as exc:
        raise BridgeError(f"swbpy2 import failed in {sys.executable}: {type(exc).__name__}: {exc}. "
                          "Select a configured TCAD Python interpreter or environment wrapper in Sentaurus settings.") from exc
    return swbpy2


def load_tree(project: Path):
    swbpy2 = import_swbpy2()
    deck = swbpy2.Deck(str(project))
    tree = deck.getGtree()
    tree.LoadTree()
    return deck, tree


def normalize_status(value: Any) -> str:
    status = str(value).strip().lower()
    aliases = {
        "new": "none",
        "completed": "done", "success": "done",
        "error": "failed", "failure": "failed",
        "cancelled": "aborted", "canceled": "aborted", "killed": "aborted",
    }
    return aliases.get(status, status)


def node_status(tree: Any, node: int) -> str:
    try:
        status = normalize_status(tree.NodeStatus(node, detect_virtual=True))
    except TypeError:
        try:
            if bool(tree.NodeIsVirtual(node)):
                return "virtual"
        except Exception:
            pass
        status = normalize_status(tree.NodeStatus(node))
    if status not in {"none", "ready", "pending", "queued", "running", "done", "failed", "aborted", "virtual", "pruned"}:
        raise BridgeError(f"unsupported SWB node status for node {node}: {status}")
    return status


def requested_nodes(tree: Any, request: dict[str, Any]) -> list[int]:
    raw = request.get("nodeIds")
    if raw is None:
        scope = request.get("scope", "leaves")
        if scope not in {"leaves", "all"}:
            raise BridgeError("nodes.scope must be leaves or all")
        nodes = [int(item) for item in (tree.AllNodes() if scope == "all" else tree.AllLeafNodes())]
    elif not isinstance(raw, list) or not raw or any(not isinstance(item, int) or isinstance(item, bool) or item <= 0 for item in raw):
        raise BridgeError("nodeIds must be a non-empty array of positive integers")
    else:
        nodes = sorted(set(int(item) for item in raw))
    if len(nodes) > MAX_ITEMS:
        raise BridgeError(f"node query exceeds Bridge limit ({MAX_ITEMS})")
    missing = [node for node in nodes if not bool(tree.NodeExists(node))]
    if missing:
        raise BridgeError(f"missing node(s): {', '.join(map(str, missing[:20]))}")
    return nodes


def node_records(tree: Any, nodes: list[int]) -> list[dict[str, Any]]:
    records = []
    for node in nodes:
        label = str(tree.NodeTool(node))
        try:
            tool_type = str(tree.DBTool(label))
        except Exception:
            tool_type = label
        status = node_status(tree, node)
        records.append({
            "id": node, "status": status, "isVirtual": bool(tree.NodeIsVirtual(node)),
            "isPruned": status == "pruned", "tool": label, "toolType": tool_type,
        })
    return records


def case_records(tree: Any, nodes: list[int]) -> list[dict[str, Any]]:
    params = [str(item) for item in tree.AllPnames()]
    records = node_records(tree, nodes)
    for record in records:
        record["params"] = {name: str(tree.NodePval(record["id"], name)) for name in params}
    return records


def fact_equal(actual: Any, wanted: Any) -> bool:
    try:
        actual_number, wanted_number = float(actual), float(wanted)
        if math.isfinite(actual_number) and math.isfinite(wanted_number):
            return actual_number == wanted_number
    except (TypeError, ValueError):
        pass
    return str(actual).strip() == str(wanted).strip()


def case_filter_spec(tree: Any, request: dict[str, Any]) -> tuple[dict[str, list[Any]], str | None, set[str]]:
    raw_params = request.get("params") or {}
    if not isinstance(raw_params, dict):
        raise BridgeError("cases params must be an object")
    known_params = {str(item) for item in tree.AllPnames()}
    unknown = sorted(set(map(str, raw_params)) - known_params)
    if unknown:
        raise BridgeError(f"unknown case parameter(s): {', '.join(unknown)}")
    wanted_params: dict[str, list[Any]] = {}
    for name, raw in raw_params.items():
        values = raw if isinstance(raw, list) else [raw]
        if not values or any(isinstance(value, (dict, list)) for value in values):
            raise BridgeError(f"case parameter {name} must contain one or more scalar values")
        wanted_params[str(name)] = values
    tool_label = request.get("toolLabel")
    if tool_label is not None and (not isinstance(tool_label, str) or not tool_label.strip()):
        raise BridgeError("toolLabel must be a non-empty string")
    statuses = request.get("statuses")
    if statuses is not None:
        if not isinstance(statuses, list) or not statuses:
            raise BridgeError("statuses must be a non-empty array")
        normalized_statuses = {normalize_status(item) for item in statuses}
        unknown_statuses = sorted(normalized_statuses - {"none", "ready", "pending", "queued", "running", "done", "failed", "aborted", "virtual", "pruned"})
        if unknown_statuses:
            raise BridgeError(f"unknown case status(es): {', '.join(unknown_statuses)}")
    else:
        normalized_statuses = set()
    return wanted_params, tool_label, normalized_statuses


def params_match(actual: dict[str, Any], wanted: dict[str, list[Any]]) -> bool:
    return all(any(fact_equal(actual.get(name), value) for value in values) for name, values in wanted.items())


def filtered_case_records(tree: Any, nodes: list[int], request: dict[str, Any]) -> list[dict[str, Any]]:
    records = case_records(tree, nodes)
    wanted_params, tool_label, normalized_statuses = case_filter_spec(tree, request)
    return [
        record for record in records
        if (tool_label is None or record["tool"] == tool_label)
        and (not normalized_statuses or record["status"] in normalized_statuses)
        and params_match(record["params"], wanted_params)
    ]


def grouped_case_records(project: Path, tree: Any, leaves: list[int], request: dict[str, Any]) -> list[dict[str, Any]]:
    wanted_params, tool_label, normalized_statuses = case_filter_spec(tree, request)
    param_names = [str(item) for item in tree.AllPnames()]
    grouped: dict[tuple[str, ...], dict[str, Any]] = {}
    for leaf in leaves:
        params = {name: str(tree.NodePval(leaf, name)) for name in param_names}
        if not params_match(params, wanted_params):
            continue
        records = []
        for node in [leaf, *(int(item) for item in tree.NodeAncestors(leaf))]:
            try:
                if not bool(tree.NodeExists(node)):
                    continue
            except Exception:
                continue
            record = node_records(tree, [node])[0]
            if tool_label is not None and record["tool"] != tool_label:
                continue
            if normalized_statuses and record["status"] not in normalized_statuses:
                continue
            records.append(record)
        if not records:
            continue
        signature = tuple(params[name] for name in param_names)
        group = grouped.setdefault(signature, {"params": params, "leafNodeIds": [], "nodes": {}})
        group["leafNodeIds"].append(leaf)
        for record in records:
            group["nodes"][record["id"]] = record
    result = []
    for group in grouped.values():
        result.append({
            "params": group["params"],
            "leafNodeIds": sorted(set(group["leafNodeIds"])),
            "nodes": [group["nodes"][node] for node in sorted(group["nodes"])],
        })
    return sorted(result, key=lambda group: group["leafNodeIds"][0])


def node_from_name(name: str) -> int | None:
    match = NODE_TOKEN.search(name)
    return int(match.group(1)) if match else None


def file_record(path: Path, project: Path) -> dict[str, Any] | None:
    node = node_from_name(path.name)
    if node is None:
        return None
    suffix = path.suffix.lower()
    kind = suffix[1:] if suffix else "file"
    stat = path.stat()
    return {
        "nodeId": node,
        "kind": kind,
        "path": str(path),
        "relativePath": str(path.relative_to(project)),
        "size": stat.st_size,
        "modifiedMs": round(stat.st_mtime * 1000),
    }


def output_records(project: Path, nodes: list[int] | None = None) -> list[dict[str, Any]]:
    selected = set(nodes or [])
    records: list[dict[str, Any]] = []
    for path in sorted(project.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in KNOWN_OUTPUT_SUFFIXES:
            continue
        item = file_record(path, project)
        if item is None or (selected and item["nodeId"] not in selected):
            continue
        records.append(item)
        if len(records) > MAX_ITEMS:
            raise BridgeError(f"output query exceeds Bridge limit ({MAX_ITEMS})")
    return records


def inspect(request: dict[str, Any]) -> dict[str, Any]:
    project = allowed_project(request.get("projectPath"))
    deck, tree = load_tree(project)
    del deck
    view = request.get("view")
    if view == "nodes":
        nodes = requested_nodes(tree, {**request, "scope": request.get("scope", "all")})
        return response(True, projectPath=str(project), nodes=node_records(tree, nodes))
    if view == "cases":
        nodes = requested_nodes(tree, request)
        cases = filtered_case_records(tree, nodes, request)
        groups = grouped_case_records(project, tree, nodes, request)
        matched_nodes = {node["id"] for group in groups for node in group["nodes"]}
        return response(
            True, projectPath=str(project), leafMatchCount=len(cases), matchedCount=len(matched_nodes),
            groupCount=len(groups), cases=cases, groups=groups,
        )
    if view == "summary":
        nodes = requested_nodes(tree, {"scope": "all"})
        records = node_records(tree, nodes)
        counts: dict[str, int] = {}
        tools: set[str] = set()
        for item in records:
            counts[item["status"]] = counts.get(item["status"], 0) + 1
            tools.add(item["tool"])
        return response(
            True,
            projectPath=str(project),
            experimentCount=len(tree.AllLeafNodes()),
            nodeCount=len(nodes),
            nodeStatusCounts=counts,
            tools=sorted(tools),
            parameters=[str(item) for item in tree.AllPnames()][:MAX_ITEMS],
        )
    if view == "outputs":
        nodes = requested_nodes(tree, request)
        files = output_records(project, nodes)
        result_nodes = {item["nodeId"] for item in files if Path(str(item["path"])).suffix.lower() in RESULT_SUFFIXES}
        missing = [node for node in nodes if node not in result_nodes]
        return response(
            True,
            [] if not missing else [f"PLT/TDR absent for node(s): {', '.join(map(str, missing))}; confirm the tool's output contract"],
            projectPath=str(project),
            missingResultNodeIds=missing,
            files=files,
        )
    if view == "doe":
        params = [str(item) for item in tree.AllPnames()]
        leaves = requested_nodes(tree, {})
        values: dict[str, dict[str, list[str]]] = {}
        for param in params:
            actual = [str(item) for item in tree.GetParamValues(param)]
            values[param] = {"values": actual[:MAX_ITEMS], "default": str(tree.PdefaultValue(param))}
        return response(True, projectPath=str(project), experimentCount=len(leaves), parameters=values)
    raise BridgeError("inspect.view must be summary, nodes, cases, outputs, or doe")


def resolve_run(request: dict[str, Any]) -> dict[str, Any]:
    project = allowed_project(request.get("projectPath"))
    deck, tree = load_tree(project)
    del deck
    params, tool_label, _ = case_filter_spec(tree, request)
    leaves = [int(n) for n in tree.AllLeafNodes()]
    selected: set[int] = set()
    targets: set[int] = set()
    problems: list[str] = []
    for leaf in leaves:
        values = {str(name): str(tree.NodePval(leaf, name)) for name in tree.AllPnames()}
        if not params_match(values, params):
            continue
        chain = [leaf, *(int(n) for n in tree.NodeAncestors(leaf))]
        candidates = [node for node in chain if tool_label is None and node == leaf
                      or tool_label is not None and str(tree.NodeTool(node)) == tool_label]
        for target in candidates:
            targets.add(target)
            for node in [target, *(int(n) for n in tree.NodeAncestors(target))]:
                record = node_records(tree, [node])[0]
                state = record["status"]
                if state == "pruned":
                    problems.append(f"pruned node {node} blocks target {target}")
                elif state == "virtual":
                    continue
                elif state in {"queued", "running", "ready", "pending"}:
                    problems.append(f"node {node} is {state}; monitor it instead of resubmitting")
                elif state == "done":
                    if node == target and request.get("rerunDone") is True:
                        selected.add(node)
                    elif node == target:
                        problems.append(f"target node {node} is done; rerunDone requires explicit intent")
                else:
                    selected.add(node)
    if not targets:
        return response(False, ["No matching SWB target nodes for supplied params/toolLabel"], projectPath=str(project), nodeIds=[])
    if len(selected) > MAX_ITEMS:
        raise BridgeError(f"run selection exceeds {MAX_ITEMS} nodes")
    if problems:
        return response(False, problems[:MAX_DIAGNOSTICS], projectPath=str(project),
                        targetNodeIds=sorted(targets), nodeIds=[])
    if not selected:
        return response(False, ["Selected targets require no new run; inspect their node status"], projectPath=str(project),
                        targetNodeIds=sorted(targets), nodeIds=[])
    return response(True, projectPath=str(project), targetNodeIds=sorted(targets),
                    nodeIds=sorted(selected), nodes=node_records(tree, sorted(selected)))


def probe(request: dict[str, Any]) -> dict[str, Any]:
    project = allowed_project(request.get("projectPath"))
    deck, tree = load_tree(project)
    del deck
    tool_chain: list[dict[str, str]] = []
    seen: set[str] = set()
    for raw_label in tree.AllTools():
        label = str(raw_label)
        if not label or label in seen:
            continue
        seen.add(label)
        try:
            tool = str(tree.DBTool(label))
        except Exception:
            tool = label
        tool_chain.append({"label": label, "tool": tool})
    parameter_names = [str(item) for item in tree.AllPnames()][:MAX_ITEMS]
    return response(True, projectPath=str(project), toolChain=tool_chain[:MAX_ITEMS], parameterNames=parameter_names)


def parse_spp_errors(raw: str, returncode: int) -> list[dict[str, Any]]:
    lines = raw.splitlines()
    errors: list[dict[str, Any]] = []
    for index, line in enumerate(lines):
        match = SPP_ERROR.search(line)
        if not match:
            continue
        node_match = SPP_NODE.search(line)
        source = None
        for cursor in range(index, min(index + 4, len(lines))):
            if lines[cursor].strip().lower().startswith("occured in line") and cursor + 1 < len(lines):
                source = lines[cursor + 1].strip()
                break
        errors.append({
            "message": match.group(1).strip(),
            "node": int(node_match.group(1)) if node_match else None,
            "line": source,
        })
    if returncode != 0 and not errors:
        errors.append({"message": f"preprocess failed (exit {returncode}): {' '.join(lines[-6:])}", "node": None, "line": None})
    return errors[:MAX_DIAGNOSTICS]


def preprocess(request: dict[str, Any]) -> dict[str, Any]:
    project = allowed_project(request.get("projectPath"))
    deck, tree = load_tree(project)
    nodes = requested_nodes(tree, request)
    spp = find_spp()
    if not spp:
        return response(False, ["spp binary not found; configure PATH or STROOT/STRELEASE"], projectPath=str(project), nodeIds=nodes, exitCode=127)
    deck.preprocess(nodes=nodes)
    timeout = int(os.environ.get("POWERAGENT_SENTAURUS_PREPROCESS_TIMEOUT", "300"))
    try:
        completed = subprocess.run(
            [spp, "-i", str(project)], capture_output=True, text=True,
            timeout=max(1, min(timeout, 3600)), check=False,
        )
    except subprocess.TimeoutExpired:
        return response(False, [f"spp -i timed out after {timeout} seconds"], projectPath=str(project), nodeIds=nodes, exitCode=124)
    raw = (completed.stdout or "") + (completed.stderr or "")
    errors = parse_spp_errors(raw, completed.returncode)
    log = write_operation_log(project, "preprocess", raw)
    return response(
        completed.returncode == 0 and not errors,
        [str(item["message"]) for item in errors],
        projectPath=str(project),
        nodeIds=nodes,
        exitCode=completed.returncode,
        errors=errors,
        log=log,
        outputTail=raw[-4000:],
    )


def submit(request: dict[str, Any]) -> dict[str, Any]:
    project = allowed_project(request.get("projectPath"))
    deck, tree = load_tree(project)
    nodes = requested_nodes(tree, request)
    rerun_done = request.get("rerunDone") is True
    records = node_records(tree, nodes)
    rejected = [item for item in records if item["status"] in {"virtual", "pruned", "ready", "pending"}
                or (item["status"] == "done" and not rerun_done)]
    if rejected:
        return response(False, [f"node {item['id']} is {item['status']} and was not submitted" for item in rejected], nodes=records)
    to_submit = [item["id"] for item in records if item["status"] in {"none", "failed", "aborted"} or (item["status"] == "done" and rerun_done)]
    for item in records:
        if item["id"] in to_submit and item["status"] != "none":
            tree.ChangeNodeStatus(item["id"], "none")
    if any(item["status"] != "none" for item in records if item["id"] in to_submit):
        deck.save()
    if to_submit:
        deck.run(nodes=to_submit)
    active = [item["id"] for item in records if item["status"] in {"queued", "running"}]
    return response(True, projectPath=str(project), submitted=to_submit, alreadyActive=active)


def curve_files(project: Path) -> list[dict[str, Any]]:
    records = []
    for path in sorted(project.rglob("*.plt")):
        item = file_record(path, project)
        if item is None:
            continue
        records.append(item)
        if len(records) > MAX_ITEMS:
            raise BridgeError(f"curve query exceeds Bridge limit ({MAX_ITEMS})")
    return records


def svisual_plt_datasets(project: Path, files: list[dict[str, Any]]) -> list[list[str]]:
    lines: list[str] = []
    for index, item in enumerate(files):
        lines.extend([
            f'load_file "{tcl_quote(str(item["path"]))}" -name D{index}',
            f'foreach v [list_variables -dataset D{index}] {{ puts "VAR:{index}|$v" }}',
        ])
    lines.extend(['puts "POWERAGENT_PLT_LIST_DONE"', "exit"])
    ok, output, errors = execute_svisual_tcl(
        project, "plt-list-variables", "\n".join(lines), "POWERAGENT_PLT_LIST_DONE", 120
    )
    if not ok:
        raise BridgeError("; ".join(errors))
    datasets: list[list[str]] = [[] for _ in files]
    for line in output.splitlines():
        if not line.startswith("VAR:"):
            continue
        try:
            header, variable = line.split("|", 1)
            index = int(header.split(":", 1)[1])
        except (ValueError, IndexError):
            raise BridgeError("svisual returned malformed PLT variable output")
        if index < 0 or index >= len(datasets) or not variable:
            raise BridgeError("svisual returned invalid PLT variable output")
        if variable not in datasets[index]:
            datasets[index].append(variable)
    missing = [str(files[index]["nodeId"]) for index, values in enumerate(datasets) if not values]
    if missing:
        raise BridgeError(f"svisual returned no PLT variables for node(s): {', '.join(missing)}")
    return datasets


def svisual_plt_points(
    project: Path,
    files: list[dict[str, Any]],
    axes: list[tuple[str, str]],
) -> list[list[list[float]]]:
    lines: list[str] = ["set POWERAGENT_TOTAL_POINTS 0"]
    for index, (item, (x, y)) in enumerate(zip(files, axes)):
        lines.extend([
            f'load_file "{tcl_quote(str(item["path"]))}" -name D{index}',
            f'set X{index} [get_variable_data "{tcl_quote(x)}" -dataset D{index}]',
            f'set Y{index} [get_variable_data "{tcl_quote(y)}" -dataset D{index}]',
            f'puts "COUNT:{index}|[llength $X{index}]|[llength $Y{index}]"',
            f'for {{set J 0}} {{$J < [llength $X{index}] && $J < [llength $Y{index}] && $POWERAGENT_TOTAL_POINTS <= {MAX_POINTS}}} {{incr J}} {{',
            f'    puts "POINT:{index}|[lindex $X{index} $J]|[lindex $Y{index} $J]"',
            "    incr POWERAGENT_TOTAL_POINTS",
            "}",
        ])
    lines.extend(['puts "POWERAGENT_PLT_DATA_DONE"', "exit"])
    ok, output, errors = execute_svisual_tcl(
        project, "plt-read-data", "\n".join(lines), "POWERAGENT_PLT_DATA_DONE", 180
    )
    if not ok:
        raise BridgeError("; ".join(errors))
    points: list[list[list[float]]] = [[] for _ in files]
    counts: list[tuple[int, int] | None] = [None for _ in files]
    malformed = 0
    for line in output.splitlines():
        if line.startswith("COUNT:"):
            try:
                header, x_count, y_count = line.split("|", 2)
                index = int(header.split(":", 1)[1])
                counts[index] = (int(x_count), int(y_count))
            except (ValueError, IndexError):
                malformed += 1
        elif line.startswith("POINT:"):
            try:
                header, x_value, y_value = line.split("|", 2)
                index = int(header.split(":", 1)[1])
                x, y = float(x_value), float(y_value)
                if index < 0 or index >= len(points) or not math.isfinite(x) or not math.isfinite(y):
                    raise ValueError("invalid point")
                points[index].append([x, y])
            except (ValueError, IndexError):
                malformed += 1
    if malformed:
        raise BridgeError(f"svisual returned {malformed} malformed PLT data line(s)")
    for index, count in enumerate(counts):
        if count is None or count[0] != count[1]:
            raise BridgeError(f"svisual returned inconsistent PLT axis lengths for node {files[index]['nodeId']}")
        if count[0] != len(points[index]):
            if count[0] > MAX_POINTS:
                raise ResultCollectionError(
                    f"selected PLT curves contain more than {MAX_POINTS} points; narrow the selector"
                )
            raise BridgeError(f"svisual returned incomplete PLT points for node {files[index]['nodeId']}")
    return points


def canonical_curve_family(value: Any) -> str | None:
    normalized = normalized_dataset(str(value))
    if normalized in {"idvg", "vth", "vt"}:
        return "IdVg"
    if normalized in {"iv", "idvd"}:
        return "IdVd"
    if normalized in {"bv", "breakdown"}:
        return "BV"
    return None


def file_curve_family(item: dict[str, Any]) -> str | None:
    filename = Path(str(item.get("relativePath") or item.get("path") or "")).name.lower()
    tokens = set(re.findall(r"[a-z0-9]+", filename))
    if "bv" in tokens or "breakdown" in filename:
        return "BV"
    if "idvd" in filename or "iv" in tokens:
        return "IdVd"
    if "idvg" in filename or "vth" in filename or "vt" in tokens:
        return "IdVg"
    return None


def select_curve_files(project: Path, selector: Any, *, multiple: bool) -> list[dict[str, Any]]:
    if not isinstance(selector, dict):
        raise BridgeError("selector must be an object")
    candidates = curve_files(project)
    if "path" in selector:
        wanted = str(selector["path"])
        candidates = [item for item in candidates if item["path"] == wanted or item["relativePath"] == wanted or Path(item["path"]).name == wanted]
    if "paths" in selector:
        paths = selector["paths"]
        if not isinstance(paths, list) or not paths or any(not isinstance(item, str) or not item.strip() for item in paths):
            raise BridgeError("selector.paths must be a non-empty string array")
        selected: list[dict[str, Any]] = []
        for wanted in paths:
            matched = [item for item in candidates if item["path"] == wanted or item["relativePath"] == wanted or Path(item["path"]).name == wanted]
            if not matched:
                raise BridgeError(f"curve selector path matched no file: {wanted}")
            for item in matched:
                if item not in selected:
                    selected.append(item)
        candidates = selected
    if "nodeId" in selector:
        candidates = [item for item in candidates if item["nodeId"] == selector["nodeId"]]
    if "nodeIds" in selector:
        raw_nodes = selector["nodeIds"]
        if not isinstance(raw_nodes, list) or not raw_nodes or any(not isinstance(item, int) or isinstance(item, bool) or item <= 0 for item in raw_nodes):
            raise BridgeError("selector.nodeIds must be a non-empty positive integer array")
        wanted_nodes = set(raw_nodes)
        candidates = [item for item in candidates if item["nodeId"] in wanted_nodes]

    _, tree = load_tree(project)
    wanted_params, tool_label, normalized_statuses = case_filter_spec(tree, selector)
    requested_family = selector.get("curveType") or selector.get("curve_type")
    wanted_family = canonical_curve_family(requested_family)
    if requested_family is not None and wanted_family is None:
        raise BridgeError("selector.curveType must be IV, IdVd, BV, IdVg, or VTH")
    explicit_paths = "path" in selector or "paths" in selector
    enriched: list[dict[str, Any]] = []
    for item in candidates:
        node = item["nodeId"]
        if not bool(tree.NodeExists(node)):
            continue
        case = case_records(tree, [node])[0]
        if tool_label is not None and case["tool"] != tool_label:
            continue
        if normalized_statuses and case["status"] not in normalized_statuses:
            continue
        if not params_match(case["params"], wanted_params):
            continue
        family = file_curve_family(item)
        if wanted_family is not None and family is not None and family != wanted_family and not explicit_paths:
            continue
        enriched.append({
            **item, "curveType": family or "unknown", "tool": case["tool"],
            "status": case["status"], "params": case["params"],
        })
    if not enriched:
        raise BridgeError("curve selector matched no files")
    if wanted_family is not None and not explicit_paths:
        nodes_with_typed_match = {
            item["nodeId"] for item in enriched if item["curveType"] == wanted_family
        }
        enriched = [
            item for item in enriched
            if item["curveType"] == wanted_family
            or (item["curveType"] == "unknown" and item["nodeId"] not in nodes_with_typed_match)
        ]
        if not enriched:
            raise BridgeError(f"curve selector matched no {wanted_family} files")
    if "nodeIds" in selector:
        missing_nodes = sorted(set(selector["nodeIds"]) - {item["nodeId"] for item in enriched})
        if missing_nodes:
            raise BridgeError(f"curve selector is missing files for node(s): {', '.join(map(str, missing_nodes))}")
    if not multiple and len(enriched) != 1:
        raise BridgeError(f"curve selector matched {len(enriched)} files; specify one path or nodeId")
    datasets = svisual_plt_datasets(project, enriched)
    return [{**item, "datasets": datasets[index]} for index, item in enumerate(enriched)]


def select_curve(project: Path, selector: Any) -> tuple[dict[str, Any], Path, list[str]]:
    item = select_curve_files(project, selector, multiple=False)[0]
    path = Path(str(item["path"]))
    return item, path, list(item["datasets"])


def normalized_dataset(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def terminal_quantity(columns: list[str], terminals: tuple[str, ...], quantity: str) -> str | None:
    wanted_quantity = normalized_dataset(quantity)
    for column in columns:
        normalized = normalized_dataset(column)
        if normalized.endswith(wanted_quantity) and normalized[:-len(wanted_quantity)] in terminals:
            return column
    return None


def infer_axes(columns: list[str], selector: dict[str, Any], item: dict[str, Any]) -> tuple[str, str]:
    hint = normalized_dataset(str(selector.get("curveType") or selector.get("curve_type") or ""))
    filename = Path(str(item.get("relativePath") or item.get("path") or "")).name.lower()
    filename_tokens = set(re.findall(r"[a-z0-9]+", filename))
    is_transfer = hint in {"idvg", "vth"} or "idvg" in filename or "vth" in filename
    is_output = (
        hint in {"iv", "idvd", "bv", "breakdown"}
        or "idvd" in filename
        or "breakdown" in filename
        or bool(filename_tokens & {"iv", "bv"})
    )
    gate_voltage = terminal_quantity(columns, ("gate", "g"), "OuterVoltage")
    drain_voltage = terminal_quantity(columns, ("drain", "d"), "OuterVoltage")
    drain_current = terminal_quantity(columns, ("drain", "d"), "TotalCurrent")
    source_current = terminal_quantity(columns, ("source", "s"), "TotalCurrent")
    if is_output:
        default_x = drain_voltage or ""
    elif is_transfer:
        default_x = gate_voltage or ""
    else:
        default_x = gate_voltage or drain_voltage or ""
    x = selector["x"] if isinstance(selector.get("x"), str) else default_x
    default_y = (source_current or drain_current or "") if hint == "vth" else (drain_current or source_current or "")
    y = selector["y"] if isinstance(selector.get("y"), str) else default_y
    if x not in columns or y not in columns or x == y:
        raise BridgeError(f"could not resolve curve axes; available datasets: {columns}")
    return x, y


def tdr_files(project: Path) -> list[dict[str, Any]]:
    files = [item for path in sorted(project.rglob("*.tdr")) if (item := file_record(path, project)) is not None]
    if len(files) > MAX_ITEMS:
        raise BridgeError(f"TDR query exceeds Bridge limit ({MAX_ITEMS})")
    return files


def select_tdr_files(project: Path, selector: Any, *, multiple: bool) -> list[dict[str, Any]]:
    if not isinstance(selector, dict):
        raise BridgeError("selector must be an object")
    candidates = tdr_files(project)
    if "path" in selector:
        wanted = str(selector["path"])
        candidates = [item for item in candidates if item["path"] == wanted or item["relativePath"] == wanted or Path(item["path"]).name == wanted]
    if "paths" in selector:
        paths = selector["paths"]
        if not isinstance(paths, list) or not paths or any(not isinstance(item, str) or not item.strip() for item in paths):
            raise BridgeError("selector.paths must be a non-empty string array")
        selected: list[dict[str, Any]] = []
        for wanted in paths:
            matched = [item for item in candidates if item["path"] == wanted or item["relativePath"] == wanted or Path(item["path"]).name == wanted]
            if not matched:
                raise BridgeError(f"TDR selector path matched no file: {wanted}")
            for item in matched:
                if item not in selected:
                    selected.append(item)
        candidates = selected
    if "nodeId" in selector:
        candidates = [item for item in candidates if item["nodeId"] == selector["nodeId"]]
    if "nodeIds" in selector:
        raw_nodes = selector["nodeIds"]
        if not isinstance(raw_nodes, list) or not raw_nodes or any(not isinstance(item, int) or isinstance(item, bool) or item <= 0 for item in raw_nodes):
            raise BridgeError("selector.nodeIds must be a non-empty positive integer array")
        selected_nodes = set(raw_nodes)
        candidates = [item for item in candidates if item["nodeId"] in selected_nodes]
    requested_group_nodes: list[set[int]] = []
    if any(name in selector for name in ("params", "toolLabel", "statuses")):
        _, tree = load_tree(project)
        case_request = {
            "params": selector.get("params"),
            "toolLabel": selector.get("toolLabel"),
            "statuses": selector.get("statuses"),
        }
        groups = grouped_case_records(project, tree, requested_nodes(tree, {}), case_request)
        if not groups:
            raise BridgeError("TDR case selector matched no parameter/tool/status group")
        requested_group_nodes = [{node["id"] for node in group["nodes"]} for group in groups]
        allowed_nodes = set().union(*requested_group_nodes)
        candidates = [item for item in candidates if item["nodeId"] in allowed_nodes]
    if not candidates:
        raise BridgeError("TDR selector matched no files")
    if "nodeIds" in selector:
        missing_nodes = sorted(set(selector["nodeIds"]) - {item["nodeId"] for item in candidates})
        if missing_nodes:
            raise BridgeError(f"TDR selector is missing files for node(s): {', '.join(map(str, missing_nodes))}")
    missing_groups = [sorted(nodes) for nodes in requested_group_nodes if not any(item["nodeId"] in nodes for item in candidates)]
    if missing_groups:
        leaves = [nodes[-1] for nodes in missing_groups if nodes]
        raise BridgeError(f"TDR selector is missing files for matched case group(s), including node(s): {', '.join(map(str, leaves[:20]))}")
    if not multiple and len(candidates) != 1:
        raise BridgeError(f"TDR selector matched {len(candidates)} files; specify one exact path or nodeId")
    return candidates


def tcl_quote(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$").replace("[", "\\[").replace("]", "\\]")


def execute_svisual_tcl(project: Path, operation: str, tcl: str, done_marker: str, timeout: int) -> tuple[bool, str, list[str]]:
    root = project / ".poweragent" / "sentaurus-bridge"
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".tcl", delete=False, dir=root, encoding="utf-8") as handle:
        handle.write(tcl)
        tcl_path = handle.name
    try:
        try:
            completed = run_svisual_batch(tcl_path, timeout=timeout)
        except FileNotFoundError as exc:
            return False, "", [str(exc)]
        except subprocess.TimeoutExpired:
            return False, "", [f"svisual {operation} timed out after {timeout} seconds"]
        output = (completed.stdout or "") + (completed.stderr or "")
        write_operation_log(project, operation, output)
        if completed.returncode != 0 or done_marker not in output:
            return False, output, [f"svisual {operation} did not complete (exit {completed.returncode}): {' '.join(output.splitlines()[-6:])}"]
        return True, output, []
    finally:
        try:
            Path(tcl_path).unlink()
        except OSError:
            pass


def tdr_quantities(project: Path, selector: Any) -> dict[str, Any]:
    item = select_tdr_files(project, selector, multiple=False)[0]
    path = tcl_quote(str(item["path"]))
    known_pairs = " ".join(f"{{{label} {{{variable}}}}}" for label, variable in SVISUAL_QUANTITIES.items())
    tcl = f'''
load_file "{path}" -name TDR_DATA
set p [create_plot -dataset TDR_DATA]
set vars {{}}
foreach cmd {{{{list_fields -dataset TDR_DATA}} {{list_variables -dataset TDR_DATA}}}} {{
    if {{![catch {{eval $cmd}} got]}} {{ foreach v $got {{ lappend vars $v }} }}
}}
foreach pair {{{known_pairs}}} {{
    set label [lindex $pair 0]
    set sv_var [lindex $pair 1]
    foreach probe {{{{x 0.05}} {{x 0.0}} {{y 0.0}}}} {{
        if {{![catch {{
            set cut [create_cutline -plot $p -type [lindex $probe 0] -at [lindex $probe 1]]
            set n [llength [get_variable_data $sv_var -dataset $cut]]
        }}] && $n > 0}} {{ lappend vars $label; break }}
    }}
}}
set seen {{}}
foreach v $vars {{
    if {{[lsearch -exact $seen $v] < 0}} {{ lappend seen $v; puts "VAR:$v" }}
}}
puts "LIST_DONE"
exit
'''
    ok, output, errors = execute_svisual_tcl(project, "tdr-quantities", tcl, "LIST_DONE", 60)
    if not ok:
        return response(False, errors, errorCategory="configuration" if any("not found" in error for error in errors) else "runtime", file=item)
    quantities: list[str] = []
    for line in output.splitlines():
        if line.startswith("VAR:"):
            quantity = line[4:].strip()
            if quantity and quantity not in COORDINATE_FIELDS and quantity not in quantities:
                quantities.append(quantity)
    return response(True, projectPath=str(project), file=item, quantities=quantities[:MAX_ITEMS], count=len(quantities))


def normalized_cuts(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list) or not raw or len(raw) > 16:
        raise BridgeError("tdr_linecut cuts must contain 1 to 16 cuts")
    cuts: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict) or item.get("axis") not in {"x", "y"}:
            raise BridgeError("each TDR cut requires axis x or y")
        at = item.get("at")
        if not isinstance(at, (int, float)) or isinstance(at, bool) or not math.isfinite(float(at)):
            raise BridgeError("each TDR cut requires a finite at coordinate")
        label = item.get("label")
        if label is not None and (not isinstance(label, str) or len(label) > 256):
            raise BridgeError("TDR cut label must be a string up to 256 characters")
        cuts.append({"axis": item["axis"], "at": float(at), "label": label})
    return cuts


def tdr_linecut(project: Path, selector: Any, quantity: Any, raw_cuts: Any) -> dict[str, Any]:
    if not isinstance(quantity, str) or not QUANTITY_NAME.fullmatch(quantity):
        raise BridgeError("tdr_linecut quantity must be one exact physical-quantity name")
    cuts = normalized_cuts(raw_cuts)
    files = select_tdr_files(project, selector, multiple=True)
    if len(files) * len(cuts) > 64:
        raise BridgeError("tdr_linecut supports at most 64 file/cut combinations")
    lines: list[str] = []
    for file_index, item in enumerate(files):
        lines.append(f'load_file "{tcl_quote(str(item["path"]))}" -name D{file_index}')
        lines.append(f'set P{file_index} [create_plot -dataset D{file_index}]')
    lines.append("set POWERAGENT_TOTAL_POINTS 0")
    combinations: list[tuple[dict[str, Any], dict[str, Any]]] = []
    variable = tcl_quote(SVISUAL_QUANTITIES.get(quantity, quantity))
    for file_index, item in enumerate(files):
        for cut in cuts:
            probe_index = len(combinations)
            combinations.append((item, cut))
            coordinate = "Y" if cut["axis"] == "x" else "X"
            lines.append(f'''
if {{[catch {{
    set C{probe_index} [create_cutline -plot $P{file_index} -type {cut["axis"]} -at {cut["at"]}]
    set X{probe_index} [get_variable_data "{coordinate}" -dataset $C{probe_index}]
    set V{probe_index} [get_variable_data "{variable}" -dataset $C{probe_index}]
    set N{probe_index} [llength $V{probe_index}]
    for {{set J 0}} {{$J < $N{probe_index} && $POWERAGENT_TOTAL_POINTS <= {MAX_POINTS}}} {{incr J}} {{
        puts "POINT:{probe_index}|[lindex $X{probe_index} $J]|[lindex $V{probe_index} $J]"
        incr POWERAGENT_TOTAL_POINTS
    }}
}} ERR{probe_index}]}} {{ puts "PROBE_WARN:{probe_index}|$ERR{probe_index}" }}
''')
    lines.extend(['puts "LINECUT_DONE"', "exit"])
    ok, output, errors = execute_svisual_tcl(project, "tdr-linecut", "\n".join(lines), "LINECUT_DONE", 180)
    if not ok:
        return response(False, errors, errorCategory="configuration" if any("not found" in error for error in errors) else "runtime")
    points: list[list[list[float]]] = [[] for _ in combinations]
    warnings: list[str] = []
    invalid_point_lines = 0
    for line in output.splitlines():
        if line.startswith("POINT:"):
            try:
                header, coordinate, value = line.split("|", 2)
                index = int(header.split(":", 1)[1])
                coordinate_value, quantity_value = float(coordinate), float(value)
                if index < 0 or index >= len(points) or not math.isfinite(coordinate_value) or not math.isfinite(quantity_value):
                    raise ValueError("invalid probe point")
                points[index].append([coordinate_value, quantity_value])
            except (ValueError, IndexError):
                invalid_point_lines += 1
        elif line.startswith("PROBE_WARN:"):
            warnings.append(line[:1000])
    total_points = sum(len(item) for item in points)
    if invalid_point_lines:
        return response(False, [f"svisual returned {invalid_point_lines} malformed or non-finite probe point(s)"], errorCategory="runtime")
    if total_points > MAX_POINTS:
        raise ResultCollectionError(f"TDR probes returned {total_points} points; Bridge limit is {MAX_POINTS}; narrow files or cuts")
    probes = []
    for index, (item, cut) in enumerate(combinations):
        ordered = sorted(points[index], key=lambda point: point[0])
        if not ordered:
            warnings.append(f"node {item['nodeId']} {cut['axis']}={cut['at']}: 0 points; cut may be outside the structure or quantity absent")
        probes.append({
            "nodeId": item["nodeId"], "file": item, "axis": cut["axis"], "at": cut["at"],
            "label": cut["label"], "coordinateAxis": "Y" if cut["axis"] == "x" else "X",
            "coordinateUnit": "TDR-native", "quantity": quantity, "pointCount": len(ordered), "points": ordered,
        })
    workflow_pass = all(probe["pointCount"] > 0 for probe in probes)
    return response(True, warnings, projectPath=str(project), workflowPass=workflow_pass, quantity=quantity, probes=probes, totalPoints=total_points)


def interpolate_y_to_x(xs: list[float], ys: list[float], target: float) -> dict[str, Any]:
    if len(xs) < 2 or len(xs) != len(ys):
        return {"status": "no_data", "metricValue": None}
    low, high = min(ys), max(ys)
    if target < low or target > high:
        return {"status": "out_of_range", "metricValue": None, "range": [low, high]}
    for index in range(len(ys) - 1):
        first, second = ys[index], ys[index + 1]
        if first == target:
            return {"status": "ok", "metricValue": xs[index]}
        if (first - target) * (second - target) < 0 and first != second:
            ratio = (target - first) / (second - first)
            return {"status": "ok", "metricValue": xs[index] + ratio * (xs[index + 1] - xs[index])}
    if ys[-1] == target:
        return {"status": "ok", "metricValue": xs[-1]}
    return {"status": "out_of_range", "metricValue": None, "range": [low, high]}


def curve_file_identity(item: dict[str, Any]) -> dict[str, Any]:
    return {
        key: item[key]
        for key in ("nodeId", "kind", "path", "relativePath", "size", "modifiedMs", "curveType")
        if key in item
    }


def extracted_curves(project: Path, selector: Any, *, force_vth_axes: bool = False) -> tuple[list[dict[str, Any]], int]:
    if not isinstance(selector, dict):
        raise BridgeError("selector must be an object")
    selected = select_curve_files(project, selector, multiple=True)
    axes_selector = ({"curveType": "VTH", **selector} if force_vth_axes else selector)
    axes = [infer_axes(list(item["datasets"]), axes_selector, item) for item in selected]
    point_sets = svisual_plt_points(project, selected, axes)
    total_points = sum(len(points) for points in point_sets)
    if total_points > MAX_POINTS:
        raise ResultCollectionError(
            f"selected PLT curves contain {total_points} points; Bridge limit is {MAX_POINTS}; narrow the selector"
        )
    curves = []
    for item, (x, y), points in zip(selected, axes, point_sets):
        curves.append({
            "nodeId": item["nodeId"], "tool": item["tool"], "status": item["status"],
            "params": item["params"], "file": curve_file_identity(item),
            "datasets": list(item["datasets"]), "x": x, "y": y,
            "points": points, "pointCount": len(points),
        })
    return curves, total_points


def safe_plot_stem(value: Any) -> str:
    if value is None:
        return f"sentaurus-curves-{uuid.uuid4().hex[:12]}"
    if not isinstance(value, str) or not value.strip() or len(value) > 128:
        raise BridgeError("outputName must be a non-empty string up to 128 characters")
    stem = value.strip()
    for suffix in (".png", ".jpg", ".jpeg", ".csv", ".svg"):
        if stem.lower().endswith(suffix):
            stem = stem[:-len(suffix)]
            break
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip(".-")
    if not stem:
        raise BridgeError("outputName must contain a usable filename")
    return stem


def plot_artifact_root(project: Path) -> Path:
    target = project / "artifacts" / "sentaurus" / "plots"
    current = project
    for part in ("artifacts", "sentaurus", "plots"):
        current = current / part
        if current.exists() or current.is_symlink():
            resolved = current.resolve()
            if resolved != project and not resolved.is_relative_to(project):
                raise BridgeError(f"plot artifact directory escapes the Sentaurus project: {current}")
    target.mkdir(parents=True, exist_ok=True)
    resolved_target = target.resolve()
    if resolved_target != project and not resolved_target.is_relative_to(project):
        raise BridgeError("plot artifact directory escapes the Sentaurus project")
    return resolved_target


def plot_curves(project: Path, request: dict[str, Any]) -> dict[str, Any]:
    selector = request.get("selector", {})
    curves, total_points = extracted_curves(project, selector)
    y_scale = request.get("yScale", "linear")
    if y_scale not in {"auto", "linear", "log"}:
        raise BridgeError("yScale must be auto, linear, or log")
    if y_scale == "auto":
        y_scale = "linear"
    legend_param = request.get("legendParam")
    available_params: list[str] = []
    for curve in curves:
        for name in curve["params"]:
            if name not in available_params:
                available_params.append(name)
    if legend_param is not None and (not isinstance(legend_param, str) or legend_param not in available_params):
        raise BridgeError(f"legendParam must name one selected DOE parameter; available: {available_params}")
    if legend_param:
        def legend_key(curve: dict[str, Any]) -> tuple[int, float | str]:
            value = curve["params"].get(legend_param, "")
            try:
                number = float(value)
                return (0, number) if math.isfinite(number) else (1, str(value))
            except (TypeError, ValueError):
                return (1, str(value))
        curves.sort(key=legend_key)
    stem = safe_plot_stem(request.get("outputName"))
    output_root = plot_artifact_root(project) / uuid.uuid4().hex
    output_root.mkdir(parents=True, exist_ok=True)
    image_path = output_root / f"{stem}.png"
    csv_path = output_root / f"{stem}.csv"
    legend_column = legend_param or "series"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["nodeId", legend_column, "x", "y"])
        for curve in curves:
            label = curve["params"].get(legend_param) if legend_param else f"node-{curve['nodeId']}"
            for x_value, y_value in curve["points"]:
                writer.writerow([curve["nodeId"], label, x_value, y_value])
    require_matplotlib()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9.33, 6.0))
    plotted = 0
    for curve in curves:
        label_value = curve["params"].get(legend_param) if legend_param else None
        label = f"{legend_param}={label_value}" if legend_param else f"node {curve['nodeId']}"
        points = curve["points"]
        xs = [point[0] for point in points]
        ys = [abs(point[1]) for point in points] if y_scale == "log" else [point[1] for point in points]
        if y_scale == "log":
            filtered = [(x, y) for x, y in zip(xs, ys) if y > 0]
            xs, ys = [item[0] for item in filtered], [item[1] for item in filtered]
        if not xs:
            continue
        ax.plot(xs, ys, linewidth=2.0, label=label)
        plotted += 1
    if plotted == 0:
        plt.close(fig)
        raise BridgeError("selected PLT curves contain no plottable points")
    if y_scale == "log":
        ax.set_yscale("log")
    x_names = list(dict.fromkeys(str(curve["x"]) for curve in curves))
    y_names = list(dict.fromkeys(str(curve["y"]) for curve in curves))
    ax.set_xlabel(x_names[0] if len(x_names) == 1 else "X")
    y_label = y_names[0] if len(y_names) == 1 else "Y"
    ax.set_ylabel(f"|{y_label}|" if y_scale == "log" else y_label)
    title = request.get("title")
    if title is not None and (not isinstance(title, str) or len(title) > 256):
        plt.close(fig)
        raise BridgeError("title must be a string up to 256 characters")
    ax.set_title(title or "Sentaurus PLT curves")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(image_path, dpi=150, format="png")
    plt.close(fig)
    if not image_path.is_file() or image_path.stat().st_size == 0:
        raise BridgeError("plot renderer did not create a non-empty PNG")
    return response(
        True,
        projectPath=str(project),
        sourceParser="svisual",
        curveCount=len(curves),
        totalPoints=total_points,
        xDatasets=x_names,
        yDatasets=y_names,
        yScale=y_scale,
        yTransform="abs" if y_scale == "log" else "signed",
        legendParam=legend_param,
        imagePath=str(image_path),
        imageMediaType="image/png",
        csvPath=str(csv_path),
        sourceFiles=[curve["file"] for curve in curves],
    )


def vth_current_transform(requested: Any, y: str) -> str:
    if requested is None or requested == "auto":
        normalized = normalized_dataset(y)
        return "abs" if normalized.startswith("source") and normalized.endswith("totalcurrent") else "signed"
    if requested not in {"signed", "abs"}:
        raise BridgeError("currentTransform must be auto, signed, or abs")
    return str(requested)


def transformed_vth_values(points: list[list[float]], target: float, transform: str) -> tuple[list[float], float]:
    values = [point[1] for point in points]
    if transform == "abs":
        return [abs(value) for value in values], abs(target)
    return values, target


def plot_suggestion(metric_rows: list[dict[str, Any]], requested_x: Any = None) -> dict[str, Any]:
    def value_key(value: Any) -> tuple[str, Any]:
        try:
            number = float(value)
            if math.isfinite(number):
                return ("number", number)
        except (TypeError, ValueError):
            pass
        return ("text", str(value))

    param_order: list[str] = []
    for row in metric_rows:
        params = row.get("params")
        if isinstance(params, dict):
            for name in params:
                if name not in param_order:
                    param_order.append(name)
    varying = [
        name for name in param_order
        if len({value_key(row.get("params", {}).get(name, "")) for row in metric_rows}) > 1
    ]
    if requested_x is not None and (not isinstance(requested_x, str) or requested_x not in param_order):
        raise BridgeError(f"xParam must name one selected DOE parameter; available: {param_order}")
    if isinstance(requested_x, str):
        return {
            "mode": "explicit",
            "x": requested_x,
            "y": "VTH",
            "groupBy": [name for name in varying if name != requested_x],
            "varyingParams": varying,
            "reason": "caller selected the DOE parameter used on the horizontal axis",
        }
    if len(varying) == 1:
        return {
            "mode": "single_parameter", "x": varying[0], "y": "VTH", "groupBy": [],
            "varyingParams": varying, "reason": "one DOE parameter varies across selected experiments",
        }
    if len(varying) > 1:
        unique_tuples = {
            tuple(value_key(row.get("params", {}).get(name, "")) for name in varying)
            for row in metric_rows
        }
        projected = math.prod(len({values[index] for values in unique_tuples}) for index in range(len(varying)))
        if projected == len(unique_tuples) == len(metric_rows):
            return {
                "mode": "cartesian", "x": varying[0], "y": "VTH", "groupBy": varying[1:],
                "varyingParams": varying,
                "reason": "selected experiments form a complete Cartesian product; first varying DOE parameter is the suggested x axis",
            }
    if not varying:
        return {
            "mode": "node_id", "x": "nodeId", "y": "VTH", "groupBy": [],
            "varyingParams": [],
            "reason": "no DOE parameter varies across selected experiments",
        }
    return {
        "mode": "node_id", "x": "nodeId", "y": "VTH", "groupBy": [],
        "varyingParams": varying,
        "reason": "multiple DOE parameters vary without a complete Cartesian product",
    }


def extract_vth_rows(project: Path, request: dict[str, Any], action: str) -> tuple[list[dict[str, Any]], float]:
    target = request.get("targetCurrent")
    if not isinstance(target, (int, float)) or isinstance(target, bool) or not math.isfinite(float(target)):
        raise BridgeError(f"{action} requires a finite targetCurrent")
    selector = request.get("selector", {})
    if action == "plot_vth_trend" and isinstance(selector, dict) and "curveType" not in selector and "curve_type" not in selector:
        selector = {**selector, "curveType": "VTH"}
    curves, _ = extracted_curves(project, selector, force_vth_axes=True)
    metric_rows: list[dict[str, Any]] = []
    for curve in curves:
        x, y, points = curve["x"], curve["y"], curve["points"]
        transform = vth_current_transform(request.get("currentTransform"), y)
        transformed_values, transformed_target = transformed_vth_values(points, float(target), transform)
        value = interpolate_y_to_x(
            [point[0] for point in points], transformed_values, transformed_target
        )
        metric_rows.append({
            "nodeId": curve["nodeId"], "nodeStatus": curve["status"], "tool": curve["tool"],
            "params": curve["params"], "file": curve["file"], "x": x, "y": y,
            "targetCurrent": float(target), "metric": "VTH", "unit": "V",
            "currentTransform": transform,
            "metricStatus": value["status"], "metricValue": value.get("metricValue"),
            **({"range": value["range"]} if "range" in value else {}),
        })
    return metric_rows, float(target)


def plot_vth_trend(project: Path, request: dict[str, Any]) -> dict[str, Any]:
    rows, target = extract_vth_rows(project, request, "plot_vth_trend")
    suggestion = plot_suggestion(rows, request.get("xParam"))
    x_param = str(suggestion["x"])
    group_by = [str(item) for item in suggestion["groupBy"]]
    invalid_policy = request.get("invalidMetricPolicy", "error")
    if invalid_policy not in {"error", "omit"}:
        raise BridgeError("invalidMetricPolicy must be error or omit")
    y_scale = request.get("yScale", "linear")
    if y_scale not in {"auto", "linear", "log"}:
        raise BridgeError("yScale must be auto, linear, or log")
    if y_scale == "auto":
        y_scale = "linear"

    invalid_rows = [
        row for row in rows
        if row.get("metricStatus") != "ok"
        or not isinstance(row.get("metricValue"), (int, float))
        or isinstance(row.get("metricValue"), bool)
        or not math.isfinite(float(row["metricValue"]))
    ]
    plotted_rows = [row for row in rows if row not in invalid_rows]

    stem = safe_plot_stem(request.get("outputName"))
    output_root = plot_artifact_root(project) / uuid.uuid4().hex
    output_root.mkdir(parents=True, exist_ok=True)
    image_path = output_root / f"{stem}.png"
    csv_path = output_root / f"{stem}.csv"
    param_columns: list[str] = []
    for row in rows:
        for name in row.get("params", {}):
            if name not in param_columns:
                param_columns.append(name)
    will_render = not invalid_rows or invalid_policy == "omit"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "nodeId", *param_columns, "nodeStatus", "tool", "metric", "metricStatus", "metricValue",
            "unit", "targetCurrent", "currentTransform", "xName", "yName", "file", "plotted",
        ])
        for row in rows:
            writer.writerow([
                row["nodeId"], *(row.get("params", {}).get(name, "") for name in param_columns),
                row["nodeStatus"], row["tool"], row["metric"], row["metricStatus"], row.get("metricValue"),
                row["unit"], row["targetCurrent"], row["currentTransform"], row["x"], row["y"],
                row.get("file", {}).get("relativePath", row.get("file", {}).get("path", "")),
                will_render and row not in invalid_rows,
            ])
    source_files: list[dict[str, Any]] = []
    source_paths: set[str] = set()
    for row in rows:
        source = row["file"]
        key = str(source.get("path", source.get("relativePath", "")))
        if key not in source_paths:
            source_paths.add(key)
            source_files.append(source)
    common_result = {
        "projectPath": str(project), "sourceParser": "svisual", "chartType": "line_with_markers",
        "rows": rows, "rowCount": len(rows), "plottableRowCount": len(plotted_rows),
        "omittedRowCount": len(invalid_rows), "targetCurrent": target, "unit": "V",
        "plotSuggestion": suggestion, "xParam": x_param, "groupBy": group_by,
        "invalidMetricPolicy": invalid_policy, "yScale": y_scale, "yTransform": "identity",
        "csvPath": str(csv_path), "sourceFiles": source_files,
    }
    if invalid_rows and invalid_policy == "error":
        return response(
            False,
            [f"{len(invalid_rows)} of {len(rows)} VTH rows are not plottable; inspect the metric table or set invalidMetricPolicy=omit explicitly"],
            errorCategory="result_collection", plottedRowCount=0, **common_result,
        )
    if not plotted_rows:
        return response(
            False, ["VTH trend contains no plottable metric rows"],
            errorCategory="result_collection", plottedRowCount=0, **common_result,
        )

    def numeric_x(row: dict[str, Any]) -> float:
        value = row.get("nodeId") if x_param == "nodeId" else row.get("params", {}).get(x_param)
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise BridgeError(f"VTH trend x parameter {x_param} must contain finite numeric values") from exc
        if not math.isfinite(number):
            raise BridgeError(f"VTH trend x parameter {x_param} must contain finite numeric values")
        return number

    grouped: dict[tuple[str, ...], list[tuple[float, float, dict[str, Any]]]] = {}
    for row in plotted_rows:
        metric_value = float(row["metricValue"])
        if y_scale == "log" and metric_value <= 0:
            raise BridgeError("logarithmic VTH trend requires positive metric values")
        key = tuple(str(row.get("params", {}).get(name, "")) for name in group_by)
        grouped.setdefault(key, []).append((numeric_x(row), metric_value, row))
    for points in grouped.values():
        points.sort(key=lambda item: (item[0], int(item[2]["nodeId"])))
        x_values = [item[0] for item in points]
        if len(x_values) != len(set(x_values)):
            raise BridgeError("VTH trend has duplicate x values within one group; narrow the curve selector")

    require_matplotlib()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9.33, 6.0))
    for key, points in grouped.items():
        label = ", ".join(f"{name}={value}" for name, value in zip(group_by, key)) or "VTH"
        ax.plot(
            [item[0] for item in points], [item[1] for item in points],
            marker="o", markersize=6.0, linewidth=2.0, label=label,
        )
    if y_scale == "log":
        ax.set_yscale("log")
    ax.set_xlabel(x_param)
    ax.set_ylabel("VTH (V)")
    title = request.get("title")
    if title is not None and (not isinstance(title, str) or len(title) > 256):
        plt.close(fig)
        raise BridgeError("title must be a string up to 256 characters")
    ax.set_title(title or f"VTH vs {x_param}")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(image_path, dpi=150, format="png")
    plt.close(fig)
    if not image_path.is_file() or image_path.stat().st_size == 0:
        raise BridgeError("plot renderer did not create a non-empty PNG")
    return response(
        True,
        plottedRowCount=len(plotted_rows), **common_result,
        imagePath=str(image_path), imageMediaType="image/png",
    )


def results(request: dict[str, Any]) -> dict[str, Any]:
    project = allowed_project(request.get("projectPath"))
    action = request.get("action")
    if action == "list_curves":
        selector = request.get("selector", {})
        return response(True, projectPath=str(project), sourceParser="svisual", files=select_curve_files(project, selector, multiple=True))
    if action == "list_tdr":
        selector = request.get("selector", {})
        files = tdr_files(project) if not selector else select_tdr_files(project, selector, multiple=True)
        return response(True, projectPath=str(project), files=files)
    if action == "tdr_quantities":
        return tdr_quantities(project, request.get("selector", {}))
    if action == "tdr_linecut":
        return tdr_linecut(project, request.get("selector", {}), request.get("quantity"), request.get("cuts"))
    if action == "plot_curves":
        return plot_curves(project, request)
    if action == "plot_vth_trend":
        return plot_vth_trend(project, request)
    selector = request.get("selector", {})
    if action in {"extract_curves", "extract_vth_table"}:
        curves, total_points = extracted_curves(project, selector, force_vth_axes=False) if action == "extract_curves" else ([], 0)
        if action == "extract_curves":
            return response(True, projectPath=str(project), sourceParser="svisual", curves=curves, curveCount=len(curves), totalPoints=total_points)
        metric_rows, target = extract_vth_rows(project, request, "extract_vth_table")
        return response(
            True, projectPath=str(project), sourceParser="svisual", rows=metric_rows, rowCount=len(metric_rows),
            targetCurrent=target, unit="V", plotSuggestion=plot_suggestion(metric_rows, request.get("xParam")),
        )
    item, _, columns = select_curve(project, selector)
    axes_selector = {"curveType": "VTH", **selector} if action == "extract_vth" else selector
    x, y = infer_axes(columns, axes_selector, item)
    if action == "curve_axes":
        return response(True, projectPath=str(project), sourceParser="svisual", file=item, x=x, y=y, datasets=columns)
    points = svisual_plt_points(project, [item], [(x, y)])[0]
    if action == "extract_curve":
        if len(points) > MAX_POINTS:
            raise BridgeError(f"curve has {len(points)} points; Bridge limit is {MAX_POINTS}; narrow the source curve")
        return response(True, projectPath=str(project), sourceParser="svisual", file=item, x=x, y=y, points=points, truncated=False)
    if action == "extract_vth":
        target = request.get("targetCurrent")
        if not isinstance(target, (int, float)) or isinstance(target, bool) or not math.isfinite(float(target)):
            raise BridgeError("extract_vth requires a finite targetCurrent")
        transform = vth_current_transform(request.get("currentTransform"), y)
        transformed_values, transformed_target = transformed_vth_values(points, float(target), transform)
        value = interpolate_y_to_x([point[0] for point in points], transformed_values, transformed_target)
        return response(
            True, projectPath=str(project), sourceParser="svisual", file=item, x=x, y=y, targetCurrent=target,
            currentTransform=transform, unit="V", **value,
        )
    raise BridgeError("results.action must be list_curves, curve_axes, extract_curve, extract_curves, plot_curves, plot_vth_trend, extract_vth, extract_vth_table, list_tdr, tdr_quantities, or tdr_linecut")


def doe_add(request: dict[str, Any]) -> dict[str, Any]:
    project = allowed_project(request.get("projectPath"))
    param = request.get("param")
    raw_values = request.get("values")
    template = request.get("template") or {}
    create_if_missing = request.get("createIfMissing", False)
    position = request.get("position") or {"anchor": "first"}
    if not isinstance(param, str) or not param.strip():
        raise BridgeError("param must be a non-empty string")
    if not isinstance(raw_values, list) or not raw_values:
        raise BridgeError("values must be a non-empty array")
    if not isinstance(template, dict):
        raise BridgeError("template must be an object")
    if not isinstance(create_if_missing, bool):
        raise BridgeError("createIfMissing must be boolean")
    if not isinstance(position, dict):
        raise BridgeError("position must be an object")
    values = list(dict.fromkeys(str(item).strip() for item in raw_values if str(item).strip()))
    if not values:
        raise BridgeError("values must contain at least one non-empty value")
    deck, tree = load_tree(project)
    params = [str(item) for item in tree.AllPnames()]
    active = [int(node) for node in tree.AllNodes()
              if node_status(tree, int(node)) in {"queued", "running", "ready", "pending"}]
    if active:
        raise BridgeError(f"refusing DOE edit while nodes are active: {active[:20]}")
    if param not in params:
        if not create_if_missing:
            raise BridgeError(f"unknown parameter: {param}; set createIfMissing=true to create it explicitly")
        anchor = position.get("anchor", "first")
        ref = position.get("ref")
        if anchor not in {"first", "last", "after_param", "tool_end"}:
            raise BridgeError("position.anchor must be first, last, after_param, or tool_end")
        step: int | None = None
        if anchor == "first":
            step = 1
        elif anchor == "after_param":
            if not isinstance(ref, str) or ref not in params:
                raise BridgeError("position after_param requires an existing parameter ref")
            step = int(tree.PnameStep(ref)) + 1
        elif anchor == "tool_end":
            if not isinstance(ref, str) or not ref.strip():
                raise BridgeError("position tool_end requires a tool-label ref")
            tool_steps = [int(item) for item in tree.ToolSteps(ref)]
            if not tool_steps:
                raise BridgeError(f"tool has no parameter steps: {ref}")
            step = max(tool_steps) + 1
        projected_additions = len([int(item) for item in tree.AllLeafNodes()]) * max(0, len(values) - 1)
        limit = min(int(os.environ.get("POWERAGENT_SENTAURUS_DOE_LIMIT", "500")), 5000)
        if projected_additions > limit:
            raise BridgeError(
                f"new parameter expansion would add up to {projected_additions} experiments; limit is {limit}; narrow values"
            )
        kwargs: dict[str, Any] = {"param": param, "defValue": values[0]}
        if step is not None:
            kwargs["step"] = step
        tree.AddParam(**kwargs)
        params = [str(item) for item in tree.AllPnames()]
        param_index = params.index(param)
        leaves = [int(item) for item in tree.AllLeafNodes()]
        existing = {tuple(str(tree.NodePval(node, name)) for name in params) for node in leaves}
        base_paths = list(existing)
        additions = 0
        for base in base_paths:
            for value in values[1:]:
                combo = list(base)
                combo[param_index] = value
                signature = tuple(combo)
                if signature in existing:
                    continue
                tree.AddPath(pvalues=combo, toSave=False)
                existing.add(signature)
                additions += 1
        deck.save()
        return response(
            True,
            projectPath=str(project),
            param=param,
            requestedValues=values,
            createdParameter=True,
            position={"anchor": anchor, **({"ref": ref} if ref is not None else {})},
            addedTargetValues=values,
            addedCount=additions,
        )
    unknown = sorted(set(template) - set(params))
    if unknown:
        raise BridgeError(f"unknown template parameter(s): {', '.join(unknown)}")
    leaves = [int(item) for item in tree.AllLeafNodes()]
    existing_target_values = {str(tree.NodePval(node, param)) for node in leaves}
    new_values = [value for value in values if value not in existing_target_values]
    if not new_values:
        return response(
            True,
            projectPath=str(project),
            param=param,
            requestedValues=values,
            addedTargetValues=[],
            addedCount=0,
        )
    existing = {tuple(str(tree.NodePval(node, name)) for name in params) for node in leaves}
    additions: list[tuple[str, ...]] = []
    if template:
        for value in new_values:
            combo = tuple(str(value if name == param else template.get(name, tree.PdefaultValue(name))) for name in params)
            if combo not in existing:
                additions.append(combo)
                existing.add(combo)
    else:
        current = {name: sorted({str(tree.NodePval(node, name)) for node in leaves}) for name in params}
        for name in params:
            if name != param and not current[name]:
                current[name] = [str(tree.PdefaultValue(name))]
        current[param] = new_values
        projected = math.prod(len(current[name]) for name in params)
        limit = min(int(os.environ.get("POWERAGENT_SENTAURUS_DOE_LIMIT", "500")), 5000)
        if projected > limit:
            raise BridgeError(f"DOE expansion would produce {projected} combinations; limit is {limit}; provide a template")
        for combo in itertools.product(*(current[name] for name in params)):
            if combo not in existing:
                additions.append(tuple(combo))
                existing.add(tuple(combo))
    for combo in additions:
        tree.AddPath(pvalues=list(combo), toSave=False)
    if additions:
        deck.save()
    return response(
        True,
        projectPath=str(project),
        param=param,
        requestedValues=values,
        addedTargetValues=new_values,
        addedCount=len(additions),
    )


def doe_edit(request: dict[str, Any]) -> dict[str, Any]:
    project = allowed_project(request.get("projectPath"))
    action = request.get("action")
    if action == "add_values":
        return doe_add(request)
    if action not in {"replace_values", "remove_values", "delete_param"}:
        raise BridgeError("doe-edit.action must be add_values, replace_values, remove_values or delete_param")
    param = request.get("param")
    if not isinstance(param, str) or not param.strip():
        raise BridgeError("doe-edit requires a parameter name")
    deck, tree = load_tree(project)
    if param not in [str(name) for name in tree.AllPnames()]:
        raise BridgeError(f"unknown parameter: {param}")
    old_values = [str(v) for v in tree.GetParamValues(param)]
    values = request.get("values")
    if action != "delete_param":
        if not isinstance(values, list) or not values or any(not isinstance(v, (str, int, float)) for v in values):
            raise BridgeError("doe-edit requires non-empty scalar values")
        values = [str(v).strip() for v in values]
        if any(not v for v in values) or len(set(values)) != len(values):
            raise BridgeError("DOE values must be nonempty and distinct")
        if action == "replace_values" and len(values) != len(old_values):
            raise BridgeError("replace_values must preserve the number of existing values")
        if action == "remove_values":
            if not set(values).issubset(set(old_values)):
                raise BridgeError("remove_values includes values not present in this parameter")
            if len(set(old_values) - set(values)) < 1:
                raise BridgeError("removing all parameter values is not supported")
    before_nodes = node_records(tree, [int(n) for n in tree.AllNodes()])
    busy = [item["id"] for item in before_nodes if item["status"] in {"queued", "running", "ready", "pending"}]
    if busy:
        raise BridgeError(f"refusing DOE edit while nodes are active: {busy[:20]}")
    affected = [item["id"] for item in before_nodes]
    requires_confirmation = action in {"remove_values", "delete_param"} or any(item["status"] == "done" for item in before_nodes)
    if request.get("dryRun") is True or (requires_confirmation and request.get("confirmed") is not True):
        return response(True, projectPath=str(project), action=action, param=param,
                        applied=False, confirmationRequired=requires_confirmation,
                        oldValues=old_values, requestedValues=values if action != "delete_param" else [],
                        affectedNodeIds=affected[:MAX_ITEMS],
                        diagnostics=["Review affected nodes and explicitly confirm this change before applying."] if requires_confirmation else [])
    if action == "replace_values":
        tree.ChangeParamValues(param, values, toSave=False)
    elif action == "remove_values":
        tree.RemoveParamValues(param, values, toSave=False)
    else:
        # Installed swbpy2 does not pass cleanup to the native RemoveParam call.
        # Never claim that native result files were preserved.
        tree.DeleteParam(param, toSave=False)
    deck.save()
    current = [str(v) for v in tree.GetParamValues(param)] if action != "delete_param" else []
    after = [int(n) for n in tree.AllNodes()]
    return response(True, projectPath=str(project), action=action, param=param,
                    applied=True, oldValues=old_values, currentValues=current,
                    removedNodeIds=sorted(set(affected) - set(after)),
                    addedNodeIds=sorted(set(after) - set(affected)),
                    affectedNodeIds=affected[:MAX_ITEMS],
                    resultsMayBeStale=True)


def status() -> dict[str, Any]:
    diagnostics: list[str] = []
    try:
        import_swbpy2()
        swb_available = True
    except BridgeError as exc:
        swb_available = False
        diagnostics.append(str(exc))
    spp = find_spp()
    svisual = find_svisual()
    plotting = plotting_environment()
    diagnostics.extend(plotting["plottingDiagnostics"])
    diagnostics.append("svisual 路径已配置，软件能力尚未验证；实际 PLT/TDR 操作按执行结果与产物判断。" if svisual else
                       "未找到可执行的 svisual 路径；请在 设置 → Sentaurus 环境 配置 svisual。")
    available = swb_available
    return response(
        available,
        diagnostics,
        bridgeVersion=BRIDGE_VERSION,
        configured=True,
        available=available,
        swbpy2Available=swb_available,
        pythonExecutable=sys.executable,
        pythonVersion=sys.version.split()[0],
        sppAvailable=spp is not None,
        svisualConfigured=svisual is not None,
        # status 不执行许可证软件；路径存在不能证明 svisual 软件能力可用。
        svisualAvailable=False,
        svisualVerification="unverified" if svisual else "missing",
        **plotting,
    )


def dispatch(subcommand: str, request: dict[str, Any]) -> dict[str, Any]:
    if subcommand == "status":
        return status()
    if subcommand == "probe":
        return probe(request)
    if subcommand == "browse":
        return browse(request)
    if subcommand == "table":
        return table(request)
    if subcommand == "inspect":
        return inspect(request)
    if subcommand == "resolve-run":
        return resolve_run(request)
    if subcommand == "preprocess":
        return preprocess(request)
    if subcommand == "submit":
        return submit(request)
    if subcommand == "results":
        return results(request)
    if subcommand == "doe-add":
        return doe_add(request)
    if subcommand == "doe-edit":
        return doe_edit(request)
    raise BridgeError(f"unsupported subcommand: {subcommand}")


def main() -> int:
    # JSON 传输固定使用 UTF-8，避免 Windows 本地代码页破坏中文路径。
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    args = parse_args()
    try:
        if args.allowed_root:
            configured = [item for item in os.environ.get("POWERAGENT_SENTAURUS_ALLOWED_ROOTS", "").split(os.pathsep) if item.strip()]
            os.environ["POWERAGENT_SENTAURUS_ALLOWED_ROOTS"] = os.pathsep.join([
                *(str(Path(item).expanduser().resolve()) for item in args.allowed_root),
                *configured,
            ])
        request = json.loads(sys.stdin.read() if args.request_stdin else args.request_json)
        if not isinstance(request, dict):
            raise BridgeError("request JSON must be an object")
        captured_stdout, captured_stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(captured_stdout), contextlib.redirect_stderr(captured_stderr):
            result = dispatch(args.subcommand, request)
        leaked = (captured_stdout.getvalue() + captured_stderr.getvalue()).strip()
        if leaked:
            result["apiOutputTail"] = leaked[-1000:]
            if args.subcommand in {"submit", "doe-add"} and isinstance(request.get("projectPath"), str):
                result["log"] = write_operation_log(Path(request["projectPath"]).expanduser().resolve(), args.subcommand, leaked)
    except ResultCollectionError as exc:
        result = response(False, [str(exc)], errorCategory="result_collection")
    except (BridgeError, ValueError, TypeError, OSError, subprocess.SubprocessError) as exc:
        result = response(False, [str(exc)], errorCategory="input" if isinstance(exc, BridgeError) else "runtime")
    except Exception as exc:  # swbpy2 raises release-specific exception classes
        result = response(False, [f"Sentaurus Bridge runtime failure: {exc}"], errorCategory="runtime")
    serialized = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
    # 目录树是界面数据，不进入模型上下文；仍遵守传输层的 2 MB 上限。
    browser_tree = (args.subcommand == "browse" and "directoryArchive" in result) or (args.subcommand == "table" and "tableArchive" in result)
    limit = 2_000_000 if browser_tree else MAX_JSON_CHARS
    size = len(serialized.encode("utf-8")) if browser_tree else len(serialized)
    if size > limit:
        serialized = json.dumps(
            response(False, [f"Bridge response exceeded {limit} {'bytes' if browser_tree else 'characters'}; narrow the query"], errorCategory="result_collection"),
            ensure_ascii=False,
            separators=(",", ":"),
        )
    sys.stdout.write(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
