"""The Sentaurus controller speaks the plugin bridge JSON contract."""

import json
import sys

from poweragent.declarative.controllers import SentaurusController


BRIDGE = r"""
import json
import os
import sys

request = json.loads(sys.stdin.read())
subcommand = sys.argv[1]
nodes = request.get("nodeIds") or [1]
if subcommand == "inspect":
    payload = {
        "schemaVersion": "poweragent.sentaurus-bridge/v1",
        "ok": True,
        "diagnostics": [],
        "nodes": [{"id": node, "status": "done"} for node in nodes],
    }
else:
    payload = {
        "schemaVersion": "poweragent.sentaurus-bridge/v1",
        "ok": True,
        "diagnostics": [],
        "subcommand": subcommand,
        "projectPath": request.get("projectPath"),
    }
with open(os.environ["BRIDGE_INVOCATION_LOG"], "a", encoding="utf-8") as stream:
    stream.write(json.dumps({"argv": sys.argv[1:], "request": request}) + "\n")
sys.stdout.write(json.dumps(payload))
"""


def test_run_nodes_uses_one_json_request_per_bridge_call(tmp_path, monkeypatch):
    project = tmp_path / "swb"
    project.mkdir()
    (project / "gtree.dat").write_text("project", encoding="utf-8")
    bridge = tmp_path / "sentaurus_bridge.py"
    bridge.write_text(BRIDGE, encoding="utf-8")
    log_path = tmp_path / "bridge-invocations.jsonl"
    monkeypatch.setenv("POWERAGENT_SENTAURUS_EXECUTABLE", sys.executable)
    monkeypatch.setenv("BRIDGE_INVOCATION_LOG", str(log_path))

    controller = SentaurusController(bridge_path=bridge, poll_interval_seconds=1)
    result = controller.run_nodes(project, [4], interval=1, timeout=5)

    assert result.ok is True
    invocations = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [item["argv"][0] for item in invocations] == [
        "preprocess",
        "submit",
        "inspect",
    ]
    for item in invocations:
        assert "--request-stdin" in item["argv"]
        assert "--allowed-root" in item["argv"]
        assert item["request"]["projectPath"] == str(project.resolve())
    assert invocations[0]["request"]["nodeIds"] == [4]
    assert invocations[2]["request"]["view"] == "nodes"


def test_python_path_rejects_a_shell_command(monkeypatch):
    monkeypatch.setenv("POWERAGENT_SENTAURUS_EXECUTABLE", "python -c pass")
    controller = SentaurusController()
    try:
        controller.python_executable()
    except ValueError as error:
        assert "one_executable" in str(error)
    else:
        raise AssertionError("shell command was accepted")
