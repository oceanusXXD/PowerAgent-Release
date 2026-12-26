"""Tests for memory system."""

import json
import os
import tempfile

import pytest

from poweragent.memory.case_library import CaseLibrary
from poweragent.memory.global_memory import GlobalMemory
from poweragent.memory.skill_library import SkillLibrary


class TestSkillLibrary:
    def test_get_known_key(self):
        lib = SkillLibrary()
        content = lib.get("resurf")
        assert "RESURF" in content
        assert "candidate" in content.lower()

    def test_get_unknown_key(self):
        lib = SkillLibrary()
        assert lib.get("nonexistent") == ""

    def test_available_keys(self):
        lib = SkillLibrary()
        keys = lib.available_keys()
        assert "ldmos-topology" in keys
        assert "sentaurus" in keys

    def test_get_multiple(self):
        lib = SkillLibrary()
        content = lib.get_multiple(["resurf", "fom"])
        assert "RESURF" in content
        assert "FOM" in content


class TestCaseLibrary:
    def test_store_and_retrieve(self):
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
            f.write(b"[]")
        try:
            lib = CaseLibrary(path)
            lib.store({
                "task_id": "t1",
                "tags": ["SR-LDMOS", "80V"],
                "summary": "Test case",
            })
            results = lib.retrieve(["SR-LDMOS", "80V"])
            assert len(results) == 1
            assert results[0]["task_id"] == "t1"
        finally:
            os.unlink(path)

    def test_jaccard_similarity(self):
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
            f.write(b"[]")
        try:
            lib = CaseLibrary(path)
            lib.store({"task_id": "t1", "tags": ["SR-LDMOS", "80V", "optimization"]})
            lib.store({"task_id": "t2", "tags": ["DR-LDMOS", "120V", "optimization"]})

            # Query should prefer t1 (more tag overlap)
            results = lib.retrieve(["SR-LDMOS", "80V"], top_k=2)
            assert results[0]["task_id"] == "t1"
        finally:
            os.unlink(path)

    def test_deduplication(self):
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
            f.write(b"[]")
        try:
            lib = CaseLibrary(path)
            lib.store({"task_id": "t1", "tags": ["a"], "version": 1})
            lib.store({"task_id": "t1", "tags": ["a"], "version": 2})
            assert lib.size == 1
        finally:
            os.unlink(path)


class TestGlobalMemory:
    def test_get_skill_context(self):
        mem = GlobalMemory("/tmp/nonexistent_case_lib.json")
        ctx = mem.get_skill_context(["resurf"])
        assert "RESURF" in ctx
