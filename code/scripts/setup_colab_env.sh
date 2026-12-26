#!/usr/bin/env bash
set -euo pipefail

echo "=== PowerAgent 10-Benchmark Colab / Linux Setup ==="
apt-get update -y && apt-get install -y swig libglu1-mesa-dev xorg-dev

python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements_colab.txt

# Optional: install ngspice >=42 if conda/mamba is available (avoids ngspice-41 DC sweep bug)
if command -v mamba >/dev/null 2>&1; then
  mamba install -y -c conda-forge "ngspice>=42" || echo "WARN: ngspice install failed"
elif command -v conda >/dev/null 2>&1; then
  conda install -y -c conda-forge "ngspice>=42" || echo "WARN: ngspice install failed"
else
  echo "INFO: conda/mamba not found. Use condacolab to install ngspice>=42 for D1-A/D1-B."
fi

# JAHS-Bench-201 (D3-A/D3-B) requires Python <=3.10 on PyPI
PY_VER=$(python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
if [[ "${PY_VER}" == "3.10" || "${PY_VER}" == "3.9" ]]; then
  python -m pip install jahs-bench && python -m jahs_bench.download --target surrogates || echo "WARN: jahs-bench install failed"
else
  echo "INFO: Current Python is ${PY_VER}. Create a Python 3.10 conda env for D3-A/D3-B (jahs-bench requires Python <3.11)."
fi

python scripts/run_experiment_suite.py --mode check-env
