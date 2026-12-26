#!/usr/bin/env python3
"""Add one parameter combination to a Sentaurus Workbench DOE tree."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


RESULT_PREFIX = "POWERAGENT_DOE_JSON="


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--parameters-json", required=True)
    return parser.parse_args()


def _format_value(value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError("parameter values must be numeric or strings")
    if isinstance(value, float) and abs(value) >= 1e5:
        return f"{value:.8g}".replace("e+", "e")
    return str(value)


def main() -> int:
    args = parse_args()
    project = Path(args.project).expanduser().resolve()
    if not (project / "gtree.dat").is_file():
        print(f"Not a Sentaurus project: {project}")
        return 2
    roots = [
        Path(item).expanduser().resolve()
        for item in os.environ.get("POWERAGENT_SENTAURUS_ALLOWED_ROOTS", "").split(os.pathsep)
        if item.strip()
    ]
    if not roots or not any(
        project == root or project.is_relative_to(root) for root in roots
    ):
        print("projectPath is outside POWERAGENT_SENTAURUS_ALLOWED_ROOTS")
        return 2
    try:
        requested = json.loads(args.parameters_json)
    except json.JSONDecodeError as error:
        print(f"Invalid parameter JSON: {error}")
        return 2
    if not isinstance(requested, dict) or not requested:
        print("Parameter JSON must be a non-empty object")
        return 2

    from swbpy2 import Deck

    deck = Deck(str(project))
    tree = deck.getGtree()
    tree.LoadTree()
    names = [str(name) for name in tree.AllPnames()]
    unknown = sorted(set(requested) - set(names))
    if unknown:
        print(f"Unknown parameters: {unknown}; available={names}")
        return 2

    pvalues = [
        _format_value(
            requested[name] if name in requested else tree.PdefaultValue(name)
        )
        for name in names
    ]
    target = tuple(pvalues)
    matching = [
        int(node)
        for node in tree.AllLeafNodes()
        if tuple(str(tree.NodePval(node, name)) for name in names) == target
    ]
    added = False
    if not matching:
        tree.AddPath(pvalues=pvalues, toSave=False)
        deck.save()
        tree.LoadTree()
        matching = [
            int(node)
            for node in tree.AllLeafNodes()
            if tuple(str(tree.NodePval(node, name)) for name in names) == target
        ]
        added = True
    if not matching:
        print("Sentaurus did not materialize a matching DOE leaf")
        return 1
    payload = {
        "ok": True,
        "added": added,
        "parameter_order": names,
        "leaf_nodes": matching,
    }
    print(RESULT_PREFIX + json.dumps(payload, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
