"""YAHPO-compatible conditional ML algorithm selection & HPO benchmark.

Models heterogeneous model families (ElasticNet/LogReg, DecisionTree, RandomForest,
GradientBoosting) with model-specific continuous/integer hyperparameter spaces.
"""

from __future__ import annotations

import time
from typing import Dict, List, Mapping
import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from ..simulator.interface import SimResult, Topology
from .base import DomainAdapter, DomainSpec, make_domain_topology


class YAHPOStyleMLDomain(DomainAdapter):
    """Conditional ML algorithm selection + HPO benchmark (heterogeneous dims 2D-5D)."""

    spec = DomainSpec(
        name="ml_hpo_yahpo_style",
        objective_name="CV_ROC_AUC",
        objective_direction="maximize",
        domain_knowledge=(
            "You support machine learning algorithm selection and hyperparameter optimization. "
            "Linear models (ElasticNet/LogReg) converge rapidly in 2D but underfit nonlinear decision boundaries; "
            "DecisionTrees are fast (3D) but exhibit high variance; RandomForest (4D) reduces variance via bagging; "
            "GradientBoosting (5D) achieves higher ceiling on complex tabular tasks when learning rate, depth, and "
            "subsampling are well-tuned, though early probes may underperform due to higher dimensionality."
        ),
        diagnostic_description="Per-fold validation AUC vector, train-val overfit gap, and wall-clock fit time.",
        operators=("select_model_family",),
        homogeneous_dimension=False,
    )

    def __init__(self, *, dataset: str = "breast_cancer", n_splits: int = 3, seed: int = 42) -> None:
        super().__init__()
        self.dataset_name = dataset
        self.n_splits = n_splits
        self.seed = seed
        if dataset == "breast_cancer":
            data = load_breast_cancer()
            X, y = data.data, data.target
        elif dataset == "wine":
            data = load_wine()
            X, y = data.data, (data.target == 0).astype(int)
        elif dataset == "digits":
            data = load_digits()
            X, y = data.data[:400], (data.target[:400] % 2 == 0).astype(int)
        else:
            raise ValueError(f"unknown_ml_dataset:{dataset}")
        self.X = StandardScaler().fit_transform(X)
        self.y = y
        self.splits = list(
            StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(self.X, self.y)
        )

    def candidate_topologies(self) -> List[Topology]:
        return [
            make_domain_topology(
                name="ElasticNet-LogReg",
                type_id="elasticnet",
                domain_name=f"ml_hpo_{self.dataset_name}",
                param_bounds={"log10_C": (-3.0, 2.0), "l1_ratio": (0.0, 1.0)},
                structural_parameters={"model_family": "elasticnet"},
            ),
            make_domain_topology(
                name="DecisionTree",
                type_id="decision_tree",
                domain_name=f"ml_hpo_{self.dataset_name}",
                param_bounds={
                    "max_depth": (1.0, 16.0),
                    "min_samples_split": (2.0, 20.0),
                    "min_samples_leaf": (1.0, 10.0),
                },
                structural_parameters={"model_family": "decision_tree"},
            ),
            make_domain_topology(
                name="RandomForest",
                type_id="random_forest",
                domain_name=f"ml_hpo_{self.dataset_name}",
                param_bounds={
                    "n_estimators": (10.0, 120.0),
                    "max_depth": (2.0, 18.0),
                    "max_features": (0.2, 1.0),
                    "min_samples_leaf": (1.0, 8.0),
                },
                structural_parameters={"model_family": "random_forest"},
            ),
            make_domain_topology(
                name="GradientBoosting",
                type_id="gradient_boosting",
                domain_name=f"ml_hpo_{self.dataset_name}",
                param_bounds={
                    "log10_lr": (-2.5, -0.3),
                    "n_estimators": (20.0, 160.0),
                    "max_depth": (1.0, 6.0),
                    "subsample": (0.5, 1.0),
                    "min_samples_leaf": (1.0, 10.0),
                },
                structural_parameters={"model_family": "gradient_boosting"},
            ),
        ]

    def _build_model(self, family: str, p: Mapping[str, float]):
        if family == "elasticnet":
            return LogisticRegression(
                penalty="elasticnet",
                solver="saga",
                C=float(10.0 ** p["log10_C"]),
                l1_ratio=float(np.clip(p["l1_ratio"], 0.0, 1.0)),
                max_iter=200,
                random_state=self.seed,
            )
        if family == "decision_tree":
            return DecisionTreeClassifier(
                max_depth=max(1, int(round(p["max_depth"]))),
                min_samples_split=max(2, int(round(p["min_samples_split"]))),
                min_samples_leaf=max(1, int(round(p["min_samples_leaf"]))),
                random_state=self.seed,
            )
        if family == "random_forest":
            return RandomForestClassifier(
                n_estimators=max(10, int(round(p["n_estimators"]))),
                max_depth=max(2, int(round(p["max_depth"]))),
                max_features=float(np.clip(p["max_features"], 0.1, 1.0)),
                min_samples_leaf=max(1, int(round(p["min_samples_leaf"]))),
                random_state=self.seed,
                n_jobs=1,
            )
        if family == "gradient_boosting":
            return GradientBoostingClassifier(
                learning_rate=float(10.0 ** p["log10_lr"]),
                n_estimators=max(20, int(round(p["n_estimators"]))),
                max_depth=max(1, int(round(p["max_depth"]))),
                subsample=float(np.clip(p["subsample"], 0.4, 1.0)),
                min_samples_leaf=max(1, int(round(p["min_samples_leaf"]))),
                random_state=self.seed,
            )
        raise ValueError(f"unknown_model_family:{family}")

    def evaluate(self, topology: Topology, params: Mapping[str, float]) -> SimResult:
        family = str(topology.structural_parameters["model_family"])
        t0 = time.perf_counter()
        val_aucs: List[float] = []
        train_aucs: List[float] = []
        for train_idx, val_idx in self.splits:
            clf = self._build_model(family, params)
            clf.fit(self.X[train_idx], self.y[train_idx])
            val_prob = clf.predict_proba(self.X[val_idx])[:, 1]
            tr_prob = clf.predict_proba(self.X[train_idx])[:, 1]
            val_aucs.append(float(roc_auc_score(self.y[val_idx], val_prob)))
            train_aucs.append(float(roc_auc_score(self.y[train_idx], tr_prob)))
        elapsed = time.perf_counter() - t0
        mean_val = float(np.mean(val_aucs))
        mean_train = float(np.mean(train_aucs))
        return SimResult(
            params={k: float(v) for k, v in params.items()},
            bv=0.0,
            rsp=0.0,
            fom=mean_val,
            efield_profile=[round(v, 4) for v in val_aucs],
            efield_peak=float(np.std(val_aucs)),
            feasible=True,
            diagnostics={
                "model_family": family,
                "cv_auc_mean": mean_val,
                "cv_auc_std": float(np.std(val_aucs)),
                "train_auc_mean": mean_train,
                "overfit_gap": float(mean_train - mean_val),
                "fit_time_s": round(elapsed, 4),
            },
        )
