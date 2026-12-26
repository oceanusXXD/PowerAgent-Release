"""Real 3-Fold CV Multi-Class Tabular AutoML on UCI load_digits (1,797 x 64 x 10 classes, ~0.1-1.3 s/eval)."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Mapping

import numpy as np
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ..simulator.interface import SimResult, Topology
from .base import DomainAdapter, DomainSpec, make_domain_topology


class AutoMLDigitsDomain(DomainAdapter):
    """Real multi-class AutoML benchmark (neg 3-fold CV log-loss, non-saturating, seconds-scale)."""

    def __init__(self) -> None:
        self.X, self.y = load_digits(return_X_y=True)
        self.cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        super().__init__()
        self.spec = DomainSpec(
            name="automl_digits_3fold",
            objective_name="Negative CV Log-Loss",
            objective_direction="maximize",
            domain_knowledge="Real 3-fold stratified CV neg_log_loss on UCI Digits (1797x64, 10 classes) across heterogeneous classifier families.",
            diagnostic_description="3-fold CV log-loss, CV std, wall-clock fit time (s).",
        )

    def candidate_topologies(self) -> List[Any]:
        return [
            make_domain_topology(
                type_id="LogReg_L2",
                name="AutoML-LogReg_L2",
                domain_name=self.spec.name,
                param_bounds={"log10_C": (-3.0, 2.0), "log10_tol": (-5.0, -2.0)},
                structure_spec={"model": "logreg"},
            ),
            make_domain_topology(
                type_id="SVC_RBF",
                name="AutoML-SVC_RBF",
                domain_name=self.spec.name,
                param_bounds={"log10_C": (-1.5, 2.5), "log10_gamma": (-4.0, -0.5), "log10_tol": (-4.0, -1.5)},
                structure_spec={"model": "svc"},
            ),
            make_domain_topology(
                type_id="RandomForest",
                name="AutoML-RandomForest",
                domain_name=self.spec.name,
                param_bounds={
                    "n_estimators": (20.0, 140.0),
                    "max_depth": (4.0, 24.0),
                    "min_samples_leaf": (1.0, 8.0),
                    "max_features_frac": (0.1, 0.8),
                },
                structure_spec={"model": "rf"},
            ),
            make_domain_topology(
                type_id="MLP_2Layer",
                name="AutoML-MLP_2Layer",
                domain_name=self.spec.name,
                param_bounds={
                    "hidden1": (24.0, 128.0),
                    "hidden2": (16.0, 96.0),
                    "log10_alpha": (-5.0, -1.0),
                    "log10_lr": (-3.5, -1.5),
                    "momentum": (0.5, 0.98),
                },
                structure_spec={"model": "mlp"},
            ),
        ]

    def evaluate(self, topology: Any, params: Mapping[str, float]) -> Dict[str, Any]:
        m = topology.structure_spec["model"]
        t0 = time.perf_counter()
        if m == "logreg":
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=10.0 ** float(params["log10_C"]),
                    tol=10.0 ** float(params["log10_tol"]),
                    max_iter=200,
                    random_state=42,
                ),
            )
        elif m == "svc":
            clf = make_pipeline(
                StandardScaler(),
                SVC(
                    C=10.0 ** float(params["log10_C"]),
                    gamma=10.0 ** float(params["log10_gamma"]),
                    tol=10.0 ** float(params["log10_tol"]),
                    probability=True,
                    random_state=42,
                ),
            )
        elif m == "rf":
            clf = RandomForestClassifier(
                n_estimators=int(round(params["n_estimators"])),
                max_depth=int(round(params["max_depth"])),
                min_samples_leaf=int(round(params["min_samples_leaf"])),
                max_features=float(params["max_features_frac"]),
                random_state=42,
                n_jobs=1,
            )
        else:
            clf = make_pipeline(
                StandardScaler(),
                MLPClassifier(
                    hidden_layer_sizes=(int(round(params["hidden1"])), int(round(params["hidden2"]))),
                    alpha=10.0 ** float(params["log10_alpha"]),
                    learning_rate_init=10.0 ** float(params["log10_lr"]),
                    momentum=float(params["momentum"]),
                    max_iter=80,
                    random_state=42,
                ),
            )
        scores = cross_val_score(clf, self.X, self.y, cv=self.cv, scoring="neg_log_loss")
        dt = time.perf_counter() - t0
        obj = float(np.mean(scores))
        return SimResult(
            params={k: float(v) for k, v in params.items()},
            bv=0.0,
            rsp=float(dt),
            fom=obj,
            efield_profile=[round(float(s), 4) for s in scores],
            efield_peak=float(np.std(scores)),
            feasible=bool(math.isfinite(obj)),
            diagnostics={
                "neg_log_loss": round(obj, 4),
                "cv_std": round(float(np.std(scores)), 4),
                "fit_time_s": round(dt, 3),
            },
        )
