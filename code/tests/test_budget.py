"""Tests for budget accounting."""

import pytest

from poweragent.outer_agent.budget import BudgetManager


class TestBudgetManager:
    def test_initial_state(self):
        bm = BudgetManager(N_max=150, n_brief=30, n_full_min=30)
        assert bm.remaining == 150
        assert bm.n_used == 0

    def test_consume(self):
        bm = BudgetManager(N_max=150, n_brief=30, n_full_min=30)
        bm.consume(30)
        assert bm.remaining == 120
        assert bm.n_used == 30

    def test_consume_exceeds_raises(self):
        bm = BudgetManager(N_max=150, n_brief=30, n_full_min=30)
        bm.consume(140)
        with pytest.raises(ValueError):
            bm.consume(20)

    def test_can_probe_another(self):
        bm = BudgetManager(N_max=150, n_brief=30, n_full_min=30)
        assert bm.can_probe_another()
        bm.consume(90)
        assert bm.can_probe_another()  # 60 >= 30+30
        bm.consume(1)
        assert not bm.can_probe_another()  # 59 < 30+30

    def test_d3_boundary(self):
        bm = BudgetManager(N_max=150, n_brief=30, n_full_min=30)
        bm.consume(90)
        assert bm.can_probe_another()  # exactly 60 = 30+30
        bm.consume(1)
        assert not bm.can_probe_another()

    def test_to_dict(self):
        bm = BudgetManager(N_max=150, n_brief=30, n_full_min=30)
        bm.consume(45)
        d = bm.to_dict()
        assert d["N_max"] == 150
        assert d["n_used"] == 45
        assert d["remaining"] == 105
