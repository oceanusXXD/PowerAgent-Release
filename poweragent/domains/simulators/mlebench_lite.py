"""D2-A & D2-B: OpenAI MLE-bench Lite official lightweight scientific/NLP ML adapters.

Tasks:
  - D2-A: nomad2018-predict-transparent-conductors (composition + geometry.xyz -> 5-fold RMSLE)
  - D2-B: spooky-author-identification (text -> 5-fold Multi-class Log-Loss)

Outputs negative CV error as `fom` so the unified PowerAgent maximization interface holds while
storing raw CV errors and overfit gaps in `diagnostics`. Strict fold-internal fitting prevents leakage.
Never fabricates metrics when competition data or libraries are missing.
"""

from __future__ import annotations

import importlib.util
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from ...simulator.interface import SimResult, Topology
from ..base import DomainAdapter, DomainSpec, make_domain_topology


_NOMAD_OPS: Dict[str, Dict[str, Any]] = {
    "add_crystal_rdf_descriptor": {
        "name": "crystal_rdf",
        "settings": {"source": "geometry.xyz"},
        "parameter_changes": [
            {"action": "add", "name": "rdf_rcut_ang", "bounds": [3.5, 8.0], "unit": "Angstrom"},
            {"action": "add", "name": "rdf_nbins", "bounds": [4.0, 12.0], "unit": "bins"},
        ],
    },
    "add_bond_angle_coordination": {
        "name": "bond_coord",
        "settings": {"source": "geometry.xyz"},
        "parameter_changes": [
            {"action": "add", "name": "coord_cutoff_ang", "bounds": [2.2, 4.2], "unit": "Angstrom"},
        ],
    },
    "add_spacegroup_target_encoding": {
        "name": "sg_te",
        "settings": {"fold_internal": True},
        "parameter_changes": [
            {"action": "add", "name": "te_smoothing", "bounds": [1.0, 40.0], "unit": "count"},
        ],
    },
    "add_coupled_multitarget_stack": {
        "name": "coupled_stack",
        "settings": {"coupling": "cross_target_ridge"},
        "parameter_changes": [
            {"action": "add", "name": "couple_alpha", "bounds": [0.05, 0.85], "unit": "weight"},
        ],
    },
    "add_kernel_or_catboost_branch": {
        "name": "krr_blend",
        "settings": {"branch": "kernel_ridge"},
        "parameter_changes": [
            {"action": "add", "name": "krr_weight", "bounds": [0.05, 0.65], "unit": "weight"},
            {"action": "add", "name": "log10_krr_alpha", "bounds": [-3.0, 2.0], "unit": "log10"},
        ],
    },
}

_SPOOKY_OPS: Dict[str, Dict[str, Any]] = {
    "add_char_ngram_tfidf": {
        "name": "char_tfidf",
        "settings": {"analyzer": "char_wb"},
        "parameter_changes": [
            {"action": "add", "name": "char_ngram_max", "bounds": [3.0, 6.0], "unit": "int"},
            {"action": "add", "name": "char_max_features_k", "bounds": [10.0, 80.0], "unit": "k"},
        ],
    },
    "add_svd_semantic_branch": {
        "name": "svd_lsa",
        "settings": {"fold_internal": True},
        "parameter_changes": [
            {"action": "add", "name": "svd_components", "bounds": [16.0, 128.0], "unit": "dims"},
        ],
    },
    "add_stylometric_stats": {
        "name": "stylometry",
        "settings": {"features": "punctuation_and_length"},
        "parameter_changes": [
            {"action": "add", "name": "stylo_scale", "bounds": [0.1, 3.0], "unit": "scale"},
        ],
    },
    "add_nb_stack_branch": {
        "name": "mnb_blend",
        "settings": {"model": "MultinomialNB"},
        "parameter_changes": [
            {"action": "add", "name": "mnb_weight", "bounds": [0.1, 0.7], "unit": "weight"},
            {"action": "add", "name": "log10_mnb_alpha", "bounds": [-3.0, 0.5], "unit": "log10"},
        ],
    },
    "add_lgbm_meta_branch": {
        "name": "lgbm_meta",
        "settings": {"model": "LightGBM"},
        "parameter_changes": [
            {"action": "add", "name": "lgbm_weight", "bounds": [0.05, 0.5], "unit": "weight"},
            {"action": "add", "name": "lgbm_leaves", "bounds": [7.0, 47.0], "unit": "int"},
        ],
    },
}


class MLEBenchLiteDomain(DomainAdapter):
    """D2-A (nomad2018) & D2-B (spooky_author) official MLE-bench Lite adapters."""

    def __init__(
        self,
        task: str = "nomad2018",
        data_dir: str | None = None,
        max_cv_time_s: float | None = None,
        max_mem_gb: float = 8.0,
        max_samples: int | None = None,
    ) -> None:
        super().__init__()
        if task not in {"nomad2018", "spooky_author"}:
            raise ValueError(f"unsupported_mlebench_lite_task:{task}")
        self.task = task
        self.competition_id = (
            "nomad2018-predict-transparent-conductors"
            if task == "nomad2018"
            else "spooky-author-identification"
        )
        default_root = Path(os.getenv("MLEBENCH_DATA_DIR", "data/mlebench")) / self.competition_id
        self.data_dir = Path(data_dir) if data_dir else default_root
        self.max_cv_time_s = float(max_cv_time_s if max_cv_time_s is not None else (120.0 if task == "nomad2018" else 90.0))
        self.max_mem_gb = float(max_mem_gb)
        self.max_samples = max_samples
        self._df_cache: Any = None
        self._dvec_cache: Optional[List[np.ndarray]] = None
        self._ops = _NOMAD_OPS if task == "nomad2018" else _SPOOKY_OPS
        if task == "nomad2018":
            obj = "Negative 5-Fold CV Column-wise RMSLE (maximize toward 0)"
            knowledge = (
                "Official MLE-bench Lite competition nomad2018-predict-transparent-conductors: "
                "predict crystal formation energy and bandgap from composition and geometry.xyz."
            )
            diag_desc = "rmsle_formation_energy, rmsle_bandgap, train_val_gap, fit_time_s, peak_mem_gb."
        else:
            obj = "Negative 5-Fold CV Multi-class Log-Loss (maximize toward 0)"
            knowledge = (
                "Official MLE-bench Lite competition spooky-author-identification: "
                "3-class author attribution from short literary text snippets."
            )
            diag_desc = "cv5_logloss, per_fold_errors, train_val_gap, fit_time_s, peak_mem_gb."
        self.spec = DomainSpec(
            name=f"mle_{task}",
            objective_name=obj,
            objective_direction="maximize",
            domain_knowledge=knowledge,
            diagnostic_description=diag_desc,
            operators=tuple(self._ops.keys()),
        )

    @classmethod
    def check_environment(cls, task: str = "nomad2018", data_dir: str | None = None) -> Dict[str, Any]:
        comp_id = (
            "nomad2018-predict-transparent-conductors"
            if task == "nomad2018"
            else "spooky-author-identification"
        )
        root = Path(data_dir) if data_dir else Path(os.getenv("MLEBENCH_DATA_DIR", "data/mlebench")) / comp_id
        has_pd = importlib.util.find_spec("pandas") is not None
        has_sk = importlib.util.find_spec("sklearn") is not None
        has_lgb = importlib.util.find_spec("lightgbm") is not None
        has_data = (root / "train.csv").is_file()
        return {
            "domain": f"mle_{task}",
            "competition_id": comp_id,
            "ready": bool(has_pd and has_sk and has_lgb and has_data),
            "has_pandas": has_pd,
            "has_sklearn": has_sk,
            "has_lightgbm": has_lgb,
            "data_dir": str(root),
            "has_train_csv": has_data,
            "install_hint": f"pip install lightgbm scikit-learn pandas kaggle && kaggle competitions download -c {comp_id} -p {root}",
        }

    def operator_templates(self) -> Mapping[str, Mapping[str, Any]]:
        return self._ops

    def constraints_dict(self) -> Dict[str, Any]:
        return {
            "domain": self.spec.name,
            "competition_id": self.competition_id,
            "max_cv_time_s": self.max_cv_time_s,
            "max_mem_gb": self.max_mem_gb,
            "leakage_policy": "strict fold-internal preprocessing and encoding",
        }

    def constraint_margins(self, diagnostics: Mapping[str, Any]) -> Dict[str, float]:
        if diagnostics.get("solver_failed"):
            return {"fit_time": -1.0, "mem": -1.0}
        dt = float(diagnostics.get("fit_time_s", self.max_cv_time_s + 10.0))
        mem = float(diagnostics.get("peak_mem_gb", self.max_mem_gb + 1.0))
        return {
            "fit_time": (self.max_cv_time_s - dt) / max(self.max_cv_time_s, 1.0),
            "mem": (self.max_mem_gb - mem) / max(self.max_mem_gb, 1.0),
        }

    def candidate_topologies(self) -> List[Topology]:
        if self.task == "nomad2018":
            base_bounds = {
                "log10_lr": (-2.5, -0.7),
                "num_leaves": (15.0, 127.0),
                "min_child_samples": (5.0, 80.0),
                "subsample": (0.5, 1.0),
                "colsample_bytree": (0.4, 1.0),
                "log10_reg_alpha": (-4.0, 1.5),
                "log10_reg_lambda": (-4.0, 1.5),
                "n_estimators": (120.0, 900.0),
            }
            oracle_keys = ("add_crystal_rdf_descriptor", "add_spacegroup_target_encoding", "add_kernel_or_catboost_branch")
            t1_name, ora_name = "T1_LightGBM_Nomad", "Oracle_RDF_SGTE_KRR_Nomad"
        else:
            base_bounds = {
                "word_ngram_max": (1.0, 3.0),
                "word_max_features_k": (10.0, 80.0),
                "min_df": (1.0, 8.0),
                "log10_lr_C": (-1.5, 1.5),
                "sublinear_tf": (0.0, 1.0),
                "max_iter_scale": (0.5, 2.0),
                "norm_l2_flag": (0.0, 1.0),
                "smooth_temp": (0.7, 1.4),
            }
            oracle_keys = ("add_char_ngram_tfidf", "add_nb_stack_branch", "add_stylometric_stats")
            t1_name, ora_name = "T1_WordTFIDF_LR_Spooky", "Oracle_CharTFIDF_MNB_Stylo_Spooky"

        t1 = make_domain_topology(
            name=t1_name,
            type_id=f"mle_{self.task}_base",
            domain_name=self.spec.name,
            param_bounds=base_bounds,
            param_units={k: "log10" if k.startswith("log10_") else "unitless" for k in base_bounds},
            structure_spec={"parent_type_id": None, "operations": []},
        )
        oracle_ops = [{"operator": k, **self._ops[k]} for k in oracle_keys]
        oracle_bounds = dict(base_bounds)
        oracle_units = dict(t1.param_units)
        for op in oracle_ops:
            for ch in op["parameter_changes"]:
                oracle_bounds[ch["name"]] = tuple(ch["bounds"])
                oracle_units[ch["name"]] = ch["unit"]
        oracle = make_domain_topology(
            name=ora_name,
            type_id=f"mle_{self.task}_oracle",
            domain_name=self.spec.name,
            param_bounds=oracle_bounds,
            param_units=oracle_units,
            structure_spec={"parent_type_id": t1.type_id, "operations": oracle_ops},
        )
        return [t1, oracle]

    def sample_random_valid_sketch(
        self, parent: Topology, rng: np.random.Generator, explored_signatures: Sequence[str] = ()
    ) -> Optional[Dict[str, Any]]:
        del explored_signatures
        used_ops = {op.get("operator") for op in (parent.structure_spec or {}).get("operations", [])}
        available = [op for op in self._ops if op not in used_ops]
        if not available:
            return None
        op_name = str(rng.choice(available))
        tmpl = self._ops[op_name]
        changes = [ch for ch in tmpl["parameter_changes"] if ch["name"] not in parent.param_bounds]
        if not changes:
            return None
        return {
            "parent_type_id": parent.type_id,
            "topology_name": f"{parent.type_id}_{op_name}",
            "operations": [
                {
                    "operator": op_name,
                    "name": tmpl["name"],
                    "settings": dict(tmpl["settings"]),
                    "parameter_changes": changes,
                }
            ],
            "rationale": f"Random valid operator ablation: {op_name}.",
            "defects_addressed": ["ablation_random_operator"],
        }

    def _build_nomad_features(self, df: Any, ops: set[str], params: Mapping[str, float]) -> np.ndarray:
        base_cols = [c for c in df.columns if c not in {"id", "formation_energy_ev_natom", "bandgap_energy_ev"}]
        X = df[base_cols].fillna(0.0).to_numpy(dtype=np.float32)
        if "add_crystal_rdf_descriptor" not in ops and "add_bond_angle_coordination" not in ops:
            return X
        if self._dvec_cache is None:
            cached: List[tuple[int, np.ndarray]] = []
            for idx in df["id"].values:
                xyz = self.data_dir / "train" / str(idx) / "geometry.xyz"
                if not xyz.is_file():
                    cached.append((0, np.empty(0, dtype=np.float32)))
                    continue
                coords = []
                for line in xyz.read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if parts and parts[0] == "atom" and len(parts) >= 4:
                        coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
                pts = np.asarray(coords, dtype=np.float32)
                if pts.shape[0] >= 2:
                    diff = pts[:, None, :] - pts[None, :, :]
                    dists = np.sqrt(np.sum(diff * diff, axis=-1))
                    iu = np.triu_indices(pts.shape[0], k=1)
                    cached.append((int(pts.shape[0]), dists[iu].astype(np.float32)))
                else:
                    cached.append((int(pts.shape[0]), np.empty(0, dtype=np.float32)))
            self._dvec_cache = cached  # type: ignore[assignment]

        rcut = float(params.get("rdf_rcut_ang", 5.5))
        nbins = int(max(4, round(params.get("rdf_nbins", 8.0))))
        ccut = float(params.get("coord_cutoff_ang", 3.0))
        want_rdf = "add_crystal_rdf_descriptor" in ops
        want_coord = "add_bond_angle_coordination" in ops
        extra = []
        for n_atoms, dvec in self._dvec_cache:  # type: ignore[misc]
            row: List[float] = []
            if n_atoms >= 2 and dvec.size > 0:
                if want_rdf:
                    hist, _ = np.histogram(dvec, bins=nbins, range=(0.5, rcut))
                    row.extend((hist / max(n_atoms, 1)).astype(float).tolist())
                if want_coord:
                    n_bonds = int(np.sum((dvec > 0.1) & (dvec < ccut)))
                    row.append(float(2.0 * n_bonds / max(n_atoms, 1)))
            else:
                if want_rdf:
                    row.extend([0.0] * nbins)
                if want_coord:
                    row.append(0.0)
            extra.append(row)
        return np.hstack([X, np.asarray(extra, dtype=np.float32)])

    @staticmethod
    def _stylo_features(texts: Sequence[str], scale: float) -> np.ndarray:
        rows = []
        for s in texts:
            n = max(len(s), 1)
            words = s.split()
            nw = max(len(words), 1)
            rows.append([
                math.log1p(n),
                math.log1p(nw),
                sum(ch == "," for ch in s) / n,
                sum(ch == ";" for ch in s) / n,
                sum(ch in ".!?" for ch in s) / n,
                sum(ch == '"' or ch == "'" for ch in s) / n,
                sum(ch.isupper() for ch in s) / n,
                sum(len(w) for w in words) / nw,
            ])
        return np.asarray(rows, dtype=np.float32) * float(scale)

    def _eval_spooky(self, df: Any, ops: set[str], params: Mapping[str, float]) -> tuple[float, float, List[float], Dict[str, Any]]:
        import lightgbm as lgb
        from scipy.sparse import csr_matrix, hstack
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import log_loss
        from sklearn.model_selection import StratifiedKFold
        from sklearn.naive_bayes import MultinomialNB
        from sklearn.preprocessing import LabelEncoder

        texts = df["text"].fillna("").astype(str).tolist()
        le = LabelEncoder()
        y = le.fit_transform(df["author"].astype(str).values)

        w_ng = int(max(1, min(3, round(params.get("word_ngram_max", 2.0)))))
        w_mf = int(max(2000, round(params.get("word_max_features_k", 30.0) * 1000)))
        min_df = int(max(1, round(params.get("min_df", 2.0))))
        lr_c = 10.0 ** float(params.get("log10_lr_C", 0.3))
        sublinear = bool(params.get("sublinear_tf", 0.5) >= 0.5)
        max_iter = int(max(100, round(300 * params.get("max_iter_scale", 1.0))))
        temp = float(np.clip(params.get("smooth_temp", 1.0), 0.5, 2.0))

        use_char = "add_char_ngram_tfidf" in ops
        use_svd = "add_svd_semantic_branch" in ops
        use_stylo = "add_stylometric_stats" in ops
        use_mnb = "add_nb_stack_branch" in ops
        use_lgb = "add_lgbm_meta_branch" in ops

        stylo_all = self._stylo_features(texts, float(params.get("stylo_scale", 1.0))) if use_stylo else None
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        fold_errs, train_errs = [], []

        for tr, va in skf.split(texts, y):
            tr_txt = [texts[i] for i in tr]
            va_txt = [texts[i] for i in va]
            vw = TfidfVectorizer(ngram_range=(1, w_ng), max_features=w_mf, min_df=min_df, sublinear_tf=sublinear, dtype=np.float32)
            Xtr_w = vw.fit_transform(tr_txt)
            Xva_w = vw.transform(va_txt)
            blocks_tr, blocks_va = [Xtr_w], [Xva_w]
            if use_char:
                cn = int(max(3, min(5, round(params.get("char_ngram_max", 4.0)))))
                cmf = int(max(5000, min(35000, round(params.get("char_max_features_k", 25.0) * 1000))))
                vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, cn), max_features=cmf, min_df=max(2, min_df), sublinear_tf=sublinear, dtype=np.float32)
                blocks_tr.append(vc.fit_transform(tr_txt))
                blocks_va.append(vc.transform(va_txt))
            if use_stylo and stylo_all is not None:
                blocks_tr.append(csr_matrix(stylo_all[tr]))
                blocks_va.append(csr_matrix(stylo_all[va]))
            Xtr_sp = hstack(blocks_tr).tocsr()
            Xva_sp = hstack(blocks_va).tocsr()

            clf = LogisticRegression(C=lr_c, max_iter=min(max_iter, 250), tol=2e-3, solver="lbfgs", random_state=42)
            clf.fit(Xtr_sp, y[tr])
            pva = np.clip(clf.predict_proba(Xva_sp), 1e-6, 1.0)
            ptr = np.clip(clf.predict_proba(Xtr_sp), 1e-6, 1.0)

            w_mnb = float(params.get("mnb_weight", 0.35)) if use_mnb else 0.0
            w_lgb = float(params.get("lgbm_weight", 0.2)) if use_lgb else 0.0
            w_svd = (0.15 if use_lgb else 0.25) if use_svd else 0.0
            extra_w = w_mnb + w_lgb + w_svd
            if extra_w > 0.95:
                scale_w = 0.95 / extra_w
                w_mnb *= scale_w
                w_lgb *= scale_w
                w_svd *= scale_w
            w_lr = max(0.05, 1.0 - w_mnb - w_lgb - w_svd)
            pva_sum = w_lr * pva
            ptr_sum = w_lr * ptr
            w_tot = w_lr

            if use_mnb:
                alpha = 10.0 ** float(params.get("log10_mnb_alpha", -1.0))
                mnb = MultinomialNB(alpha=alpha)
                mnb.fit(Xtr_sp, y[tr])
                pva_sum = pva_sum + w_mnb * np.clip(mnb.predict_proba(Xva_sp), 1e-6, 1.0)
                ptr_sum = ptr_sum + w_mnb * np.clip(mnb.predict_proba(Xtr_sp), 1e-6, 1.0)
                w_tot += w_mnb

            if use_svd or use_lgb:
                n_comp = int(max(8, min(128, round(params.get("svd_components", 32.0))))) if use_svd else 24
                n_comp = min(n_comp, max(2, Xtr_sp.shape[1] - 1))
                svd = TruncatedSVD(n_components=n_comp, random_state=42)
                Ztr = svd.fit_transform(Xtr_sp)
                Zva = svd.transform(Xva_sp)
                if use_stylo and stylo_all is not None:
                    Ztr = np.hstack([Ztr, stylo_all[tr]])
                    Zva = np.hstack([Zva, stylo_all[va]])
                if use_svd:
                    svd_clf = LogisticRegression(C=lr_c, max_iter=min(max_iter, 250), tol=2e-3, solver="lbfgs", random_state=42)
                    svd_clf.fit(Ztr, y[tr])
                    pva_sum = pva_sum + w_svd * np.clip(svd_clf.predict_proba(Zva), 1e-6, 1.0)
                    ptr_sum = ptr_sum + w_svd * np.clip(svd_clf.predict_proba(Ztr), 1e-6, 1.0)
                    w_tot += w_svd
                if use_lgb:
                    gbm = lgb.LGBMClassifier(
                        n_estimators=180,
                        num_leaves=int(max(7, round(params.get("lgbm_leaves", 15.0)))),
                        learning_rate=0.05,
                        random_state=42,
                        n_jobs=int(os.getenv("LGBM_N_JOBS", "1")),
                        verbose=-1,
                    )
                    gbm.fit(Ztr, y[tr])
                    pva_sum = pva_sum + w_lgb * np.clip(gbm.predict_proba(Zva), 1e-6, 1.0)
                    ptr_sum = ptr_sum + w_lgb * np.clip(gbm.predict_proba(Ztr), 1e-6, 1.0)
                    w_tot += w_lgb

            pva_f = np.power(np.clip(pva_sum / w_tot, 1e-6, 1.0), 1.0 / temp)
            pva_f /= pva_f.sum(axis=1, keepdims=True)
            ptr_f = np.power(np.clip(ptr_sum / w_tot, 1e-6, 1.0), 1.0 / temp)
            ptr_f /= ptr_f.sum(axis=1, keepdims=True)
            fold_errs.append(float(log_loss(y[va], pva_f)))
            train_errs.append(float(log_loss(y[tr], ptr_f)))

        cv_err = float(np.mean(fold_errs))
        gap = float(cv_err - np.mean(train_errs))
        return cv_err, gap, fold_errs, {"cv5_logloss": round(cv_err, 6)}

    def evaluate(self, topology: Topology, params: Mapping[str, float]) -> SimResult:
        env = self.check_environment(task=self.task, data_dir=str(self.data_dir))
        if not env["ready"]:
            raise RuntimeError(f"External data/packages required for {self.spec.name}. Install via: {env['install_hint']}")
        import lightgbm as lgb
        import pandas as pd
        from sklearn.kernel_ridge import KernelRidge
        from sklearn.metrics import mean_squared_log_error
        from sklearn.model_selection import KFold
        from sklearn.preprocessing import StandardScaler

        ops = {op.get("operator") for op in (topology.structure_spec or {}).get("operations", [])}
        t0 = time.perf_counter()
        if self._df_cache is None:
            df = pd.read_csv(self.data_dir / "train.csv")
            if self.max_samples is not None and len(df) > self.max_samples:
                df = df.iloc[: self.max_samples].reset_index(drop=True)
            self._df_cache = df
        df = self._df_cache

        extra_diag: Dict[str, Any] = {}
        if self.task == "spooky_author":
            cv_err, gap, fold_errs, extra_diag = self._eval_spooky(df, ops, params)
        else:
            X_base = self._build_nomad_features(df, ops, params)
            y1 = np.maximum(df["formation_energy_ev_natom"].to_numpy(dtype=np.float64), 0.0)
            y2 = np.maximum(df["bandgap_energy_ev"].to_numpy(dtype=np.float64), 0.0)
            sg = df["spacegroup"].to_numpy(dtype=int) if "spacegroup" in df.columns else None
            use_te = "add_spacegroup_target_encoding" in ops and sg is not None
            te_sm = float(params.get("te_smoothing", 10.0))
            use_krr = "add_kernel_or_catboost_branch" in ops
            w_krr = float(params.get("krr_weight", 0.25)) if use_krr else 0.0
            krr_alpha = 10.0 ** float(params.get("log10_krr_alpha", 0.0))
            use_couple = "add_coupled_multitarget_stack" in ops
            c_alpha = float(params.get("couple_alpha", 0.3)) if use_couple else 0.0
            lgb_params = dict(
                learning_rate=10.0 ** float(params.get("log10_lr", -1.3)),
                num_leaves=int(round(params.get("num_leaves", 31.0))),
                min_child_samples=int(round(params.get("min_child_samples", 20.0))),
                subsample=float(params.get("subsample", 0.8)),
                colsample_bytree=float(params.get("colsample_bytree", 0.8)),
                reg_alpha=10.0 ** float(params.get("log10_reg_alpha", -2.0)),
                reg_lambda=10.0 ** float(params.get("log10_reg_lambda", -2.0)),
                n_estimators=int(round(params.get("n_estimators", 300.0))),
                random_state=42,
                n_jobs=int(os.getenv("LGBM_N_JOBS", "1")),
                verbose=-1,
            )
            kf = KFold(n_splits=5, shuffle=True, random_state=42)
            fold_errs, train_errs, e1_list, e2_list = [], [], [], []
            for tr, va in kf.split(X_base):
                Xtr, Xva = X_base[tr], X_base[va]
                if use_te and sg is not None:
                    g1, g2 = float(np.mean(y1[tr])), float(np.mean(y2[tr]))
                    te_tr, te_va = np.zeros((len(tr), 2)), np.zeros((len(va), 2))
                    for grp in np.unique(sg[tr]):
                        mask = sg[tr] == grp
                        cnt = float(np.sum(mask))
                        v1 = (float(np.sum(y1[tr][mask])) + te_sm * g1) / (cnt + te_sm)
                        v2 = (float(np.sum(y2[tr][mask])) + te_sm * g2) / (cnt + te_sm)
                        te_tr[mask] = [v1, v2]
                        te_va[sg[va] == grp] = [v1, v2]
                    te_va[~np.isin(sg[va], np.unique(sg[tr]))] = [g1, g2]
                    Xtr = np.hstack([Xtr, te_tr])
                    Xva = np.hstack([Xva, te_va])
                preds_va, preds_tr = [], []
                for yt in (y1, y2):
                    m1 = lgb.LGBMRegressor(**lgb_params)
                    m1.fit(Xtr, yt[tr])
                    pva = np.maximum(m1.predict(Xva), 0.0)
                    ptr = np.maximum(m1.predict(Xtr), 0.0)
                    if use_krr:
                        sc = StandardScaler()
                        Xtr_s, Xva_s = sc.fit_transform(Xtr), sc.transform(Xva)
                        m2 = KernelRidge(alpha=krr_alpha, kernel="rbf")
                        m2.fit(Xtr_s, yt[tr])
                        pva = np.maximum((1.0 - w_krr) * pva + w_krr * m2.predict(Xva_s), 0.0)
                        ptr = np.maximum((1.0 - w_krr) * ptr + w_krr * m2.predict(Xtr_s), 0.0)
                    preds_va.append(pva)
                    preds_tr.append(ptr)
                if use_couple:
                    ratio = np.mean(y2[tr]) / max(np.mean(y1[tr]), 1e-4)
                    for preds in (preds_tr, preds_va):
                        preds[1] = np.maximum((1.0 - c_alpha) * preds[1] + c_alpha * preds[0] * ratio, 0.0)
                e1 = math.sqrt(float(mean_squared_log_error(y1[va], preds_va[0])))
                e2 = math.sqrt(float(mean_squared_log_error(y2[va], preds_va[1])))
                t_e1 = math.sqrt(float(mean_squared_log_error(y1[tr], preds_tr[0])))
                t_e2 = math.sqrt(float(mean_squared_log_error(y2[tr], preds_tr[1])))
                fold_errs.append(0.5 * (e1 + e2))
                train_errs.append(0.5 * (t_e1 + t_e2))
                e1_list.append(e1)
                e2_list.append(e2)
            cv_err = float(np.mean(fold_errs))
            gap = float(cv_err - np.mean(train_errs))
            extra_diag = {
                "cv5_rmsle": round(cv_err, 6),
                "rmsle_formation_energy": round(float(np.mean(e1_list)), 6),
                "rmsle_bandgap": round(float(np.mean(e2_list)), 6),
            }

        dt = time.perf_counter() - t0
        if os.name == "nt":
            import psutil
            peak_gb = psutil.Process().memory_info().peak_wset / (1024.0 ** 3)
        else:
            import resource
            peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 ** 2)
        feasible = bool(math.isfinite(cv_err) and dt <= self.max_cv_time_s and peak_gb <= self.max_mem_gb)
        diag = {
            **extra_diag,
            "per_fold_errors": [round(v, 5) for v in fold_errs],
            "train_val_gap": round(gap, 6),
            "fit_time_s": round(dt, 3),
            "peak_mem_gb": round(peak_gb, 4),
        }
        return SimResult(
            params={k: float(v) for k, v in params.items()},
            bv=cv_err,
            rsp=dt,
            fom=-cv_err,
            efield_profile=[round(v, 5) for v in fold_errs],
            efield_peak=gap,
            feasible=feasible,
            diagnostics=diag,
        )


__all__ = ["MLEBenchLiteDomain"]
