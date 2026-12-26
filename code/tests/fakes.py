"""Fake/mock objects for offline testing."""

from poweragent.llm.client import MockLLMClient
from poweragent.simulator.interface import SimResult, Topology


class FakeLLM(MockLLMClient):
    """Extended mock LLM with call tracking for test assertions."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.call_log = []

    def chat(self, messages, **kwargs):
        self.call_log.append({"messages": messages, "kwargs": kwargs})
        return super().chat(messages, **kwargs)

    @property
    def n_calls(self):
        return len(self.call_log)


class FakeDevsim:
    """Serial in-memory stand-in for the DEVSIM JSON contract."""

    def __init__(self, simulator_root, *, on_evaluation):
        del simulator_root
        self.on_evaluation = on_evaluation
        self.records = []
        self.run_calls = 0

    def get_topology(self, type_id, voltage_class):
        assert type_id == "SR-LDMOS"
        bounds = {
            "background_log10_cm3": (15.0, 15.7),
            "surface_peak_log10_cm3": (15.2, 16.7),
            "vertical_sigma_um": (0.3, 2.0),
        }
        return Topology(
            name="fixed T1 test topology",
            type_id=type_id,
            voltage_class=voltage_class,
            param_names=list(bounds),
            param_bounds=bounds,
        )

    def run(self, topology, params):
        assert topology.type_id == "SR-LDMOS"
        self.run_calls += 1
        score = sum(params.values())
        result = SimResult(
            params=dict(params),
            bv=80.0 + score / 10.0,
            rsp=5.0,
            fom=score,
            efield_profile=[1.0, 0.8, 1.1, 0.9],
            efield_peak=1.1,
            feasible=True,
            diagnostics={
                "surface_field": [1.0, 0.8, 1.1, 0.9],
                "field_nonuniformity": 0.2,
            },
        )
        record = {
            "evaluation": len(self.records) + 1,
            "topology": topology.type_id,
            "parameters": dict(params),
            "BV_V": result.bv,
            "Rsp_mohm_cm2": result.rsp,
            "FOM_MW_cm2": result.fom,
            "feasible": result.feasible,
            "diagnostics": result.diagnostics,
        }
        self.records.append(record)
        self.on_evaluation(record)
        return result
