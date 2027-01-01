"""The nine benchmarks evaluated with PowerAgent v2.1."""

from .analog_gym import AnalogGymLDODomain, AnalogGymOTADomain
from .jahs_bench_201 import JAHSBench201Domain
from .mlebench_lite import MLEBenchLiteDomain
from .pybamm_dfn_battery import PyBaMMDFNBatteryDomain
from .robogrammar_mujoco import RoboGrammarMuJoCoDomain

BENCHMARK_SUITE_REGISTRY = {
    "D1-A_analoggym_ota": lambda **kw: AnalogGymOTADomain(**kw),
    "D1-B_analoggym_ldo": lambda **kw: AnalogGymLDODomain(**kw),
    "D2-A_mle_nomad2018": lambda **kw: MLEBenchLiteDomain(task="nomad2018", **kw),
    "D3-A_jahs_cifar10": lambda **kw: JAHSBench201Domain(task="cifar10", **kw),
    "D3-B_jahs_colorectal": lambda **kw: JAHSBench201Domain(task="colorectal_histology", **kw),
    "D4-A_robogrammar_steps": lambda **kw: RoboGrammarMuJoCoDomain(terrain="steps", **kw),
    "D4-B_robogrammar_ridged_gap": lambda **kw: RoboGrammarMuJoCoDomain(terrain="ridged_gap", **kw),
    "D5-A_pybamm_fastcharge": lambda **kw: PyBaMMDFNBatteryDomain(task="fast_charge", **kw),
    "D5-B_pybamm_longlife": lambda **kw: PyBaMMDFNBatteryDomain(task="long_life", **kw),
}
