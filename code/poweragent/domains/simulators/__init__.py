"""Refactored 5-domain x 2 = 10 open-source Colab-ready benchmark suite for PowerAgent.

  P0 Core (5 domains, 1 each):
    - D1-A_analoggym_ota          (Ngspice OTA, arXiv:2409.08534)
    - D2-A_mle_nomad2018          (MLE-bench Lite, ICLR 2025)
    - D3-A_jahs_cifar10           (JAHS-Bench-201, NeurIPS 2022)
    - D4-A_robogrammar_steps      (RoboGrammar + MuJoCo)
    - D5-A_pybamm_fastcharge      (PyBaMM DFN / PyBOP, JOSS 2025)

  P1 Extended (5 domains, 2nd benchmark each):
    - D1-B_analoggym_ldo          (Ngspice dual-load LDO)
    - D2-B_mle_spooky_author      (MLE-bench Lite, ICLR 2025)
    - D3-B_jahs_colorectal        (JAHS-Bench-201 Colorectal Histology)
    - D4-B_robogrammar_ridged_gap (RoboGrammar + MuJoCo ridged-gap terrain)
    - D5-B_pybamm_longlife        (PyBaMM OKane2022 coupled degradation DFN)
"""

from .analog_gym import AnalogGymLDODomain, AnalogGymOTADomain
from .jahs_bench_201 import JAHSBench201Domain
from .mlebench_lite import MLEBenchLiteDomain
from .pybamm_dfn_battery import PyBaMMDFNBatteryDomain
from .robogrammar_mujoco import RoboGrammarMuJoCoDomain

BENCHMARK_SUITE_REGISTRY = {
    "D1-A_analoggym_ota": lambda **kw: AnalogGymOTADomain(**kw),
    "D1-B_analoggym_ldo": lambda **kw: AnalogGymLDODomain(**kw),
    "D2-A_mle_nomad2018": lambda **kw: MLEBenchLiteDomain(task="nomad2018", **kw),
    "D2-B_mle_spooky_author": lambda **kw: MLEBenchLiteDomain(task="spooky_author", **kw),
    "D3-A_jahs_cifar10": lambda **kw: JAHSBench201Domain(task="cifar10", **kw),
    "D3-B_jahs_colorectal": lambda **kw: JAHSBench201Domain(task="colorectal_histology", **kw),
    "D4-A_robogrammar_steps": lambda **kw: RoboGrammarMuJoCoDomain(terrain="steps", **kw),
    "D4-B_robogrammar_ridged_gap": lambda **kw: RoboGrammarMuJoCoDomain(terrain="ridged_gap", **kw),
    "D5-A_pybamm_fastcharge": lambda **kw: PyBaMMDFNBatteryDomain(task="fast_charge", **kw),
    "D5-B_pybamm_longlife": lambda **kw: PyBaMMDFNBatteryDomain(task="long_life", **kw),
}

BENCHMARK_TIERS = {
    "p0": [
        "D1-A_analoggym_ota",
        "D2-A_mle_nomad2018",
        "D3-A_jahs_cifar10",
        "D4-A_robogrammar_steps",
        "D5-A_pybamm_fastcharge",
    ],
    "p1": [
        "D1-B_analoggym_ldo",
        "D2-B_mle_spooky_author",
        "D3-B_jahs_colorectal",
        "D4-B_robogrammar_ridged_gap",
        "D5-B_pybamm_longlife",
    ],
}

__all__ = [
    "AnalogGymLDODomain",
    "AnalogGymOTADomain",
    "BENCHMARK_SUITE_REGISTRY",
    "BENCHMARK_TIERS",
    "JAHSBench201Domain",
    "MLEBenchLiteDomain",
    "PyBaMMDFNBatteryDomain",
    "RoboGrammarMuJoCoDomain",
]
