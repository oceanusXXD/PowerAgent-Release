"""PowerAgent-v2.1 (PLMABO-v2.1) domain-agnostic targeted optimization patch.

Applies 6 principled, zero-hardcoding algorithmic upgrades purely in memory
(never modifies frozen PowerAgent/code or v5.1 results):
  1. Auto log-space warping (lower > 0 and upper / lower >= 15.0) across
     GPModel.to_unit, LHS/warm-start init, candidate pool, dup mask, and diversity.
  2. GP ARD multi-start (n_restarts_optimizer >= 2).
  3. Adaptive feasibility sharpening (p_feas^2 when recent 15-eval FR < 0.55) +
     tighter trust-region + 1D coordinate axis steps + boundary-edge probes + dup filter.
  4. GP-gated Hybrid-A2 optional direct_params in _merged_a1_a2 (0 extra LLM calls),
     enriched with near_bound_dims statistical hint.
  5. Cross-topology shared-parameter warm-start in warped unit space.
  6. Smart outer budget: early T1 stagnation stop + dim-scaled n_brief (+ auto-extend
     if feas<16) + 20-eval runner-up sprint + stagnation bailout inside refinement.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Mapping, Optional

import numpy as np

_ACTIVE_ARCHIVE_REF: List[Any] = []


def _log_mask(lower: np.ndarray, upper: np.ndarray, ratio: float = 15.0) -> np.ndarray:
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    return (lo > 0.0) & (hi > lo) & ((hi / np.maximum(lo, 1e-300)) >= ratio)


def _to_warped_unit(X: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    mask = _log_mask(lo, hi)
    u = np.empty_like(arr, dtype=float)
    if np.any(~mask):
        span = np.maximum(hi[~mask] - lo[~mask], 1e-12)
        u[..., ~mask] = (arr[..., ~mask] - lo[~mask]) / span
    if np.any(mask):
        l_lo = np.log(lo[mask])
        l_hi = np.log(hi[mask])
        u[..., mask] = (np.log(np.clip(arr[..., mask], lo[mask], hi[mask])) - l_lo) / np.maximum(l_hi - l_lo, 1e-12)
    return np.clip(u, 0.0, 1.0)


def _from_warped_unit(u: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    uu = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    mask = _log_mask(lo, hi)
    x = np.empty_like(uu, dtype=float)
    if np.any(~mask):
        x[..., ~mask] = lo[~mask] + uu[..., ~mask] * (hi[~mask] - lo[~mask])
    if np.any(mask):
        l_lo = np.log(lo[mask])
        l_hi = np.log(hi[mask])
        x[..., mask] = np.exp(l_lo + uu[..., mask] * (l_hi - l_lo))
    return np.clip(x, lo, hi)


def _recent_feas_rate(history: Any, window: int = 15) -> float:
    obs = history.observations[-window:] if history and history.observations else []
    if not obs:
        return 1.0
    return sum(1 for o in obs if o.feasible) / len(obs)


def _dup_mask(candidates: np.ndarray, history: Any, names: List[str], lower: np.ndarray, upper: np.ndarray, tol: float = 1e-3) -> np.ndarray:
    if history is None or not history.observations:
        return np.zeros(candidates.shape[0], dtype=bool)
    X_obs = history.get_X(names)
    if X_obs.size == 0:
        return np.zeros(candidates.shape[0], dtype=bool)
    cand_u = _to_warped_unit(candidates, lower, upper)
    obs_u = _to_warped_unit(X_obs, lower, upper)
    dup = np.zeros(candidates.shape[0], dtype=bool)
    for i in range(0, candidates.shape[0], 128):
        blk = cand_u[i : i + 128, None, :]
        d_inf = np.max(np.abs(blk - obs_u[None, :, :]), axis=2)
        dup[i : i + 128] = np.min(d_inf, axis=1) < tol
    return dup


def install_v2_patch() -> None:
    """Patch loaded GPModel, PaperOptimizer, and topology_loop in memory."""
    import sys
    import poweragent.topology_loop as tl

    po = sys.modules[tl.PaperOptimizer.__module__]
    AF_NAMES = po.AF_NAMES
    GPModel = po.GPModel
    OptimizationHistory = po.OptimizationHistory
    PaperOptimizer = tl.PaperOptimizer
    SHARED_RESURF_CONTEXT = po.SHARED_RESURF_CONTEXT
    _jsonable = po._jsonable
    compute_acquisition = po.compute_acquisition

    if getattr(PaperOptimizer, "_v21_patched", False):
        return
    PaperOptimizer._v21_patched = True

    # ---- Upgrade 1: Auto log-space warping in GPModel.to_unit ----
    def v2_gp_to_unit(self: Any, X: np.ndarray) -> np.ndarray:
        return _to_warped_unit(X, self.lower, self.upper)

    GPModel.to_unit = v2_gp_to_unit

    orig_gp_init = GPModel.__init__

    # ---- Upgrade 2: ARD multi-start >= 2 ----
    def v2_gp_init(self: Any, *args, **kwargs):
        kwargs["n_restarts_optimizer"] = max(int(kwargs.get("n_restarts_optimizer", 0)), 2)
        return orig_gp_init(self, *args, **kwargs)

    GPModel.__init__ = v2_gp_init

    orig_init_points = PaperOptimizer._initial_points
    orig_candidate_pool = PaperOptimizer._candidate_pool
    orig_bo_step = PaperOptimizer._bo_step

    # ---- Upgrade 5: Log-warped LHS + cross-topology shared-parameter warm-start ----
    def v2_initial_points(self: Any, topology: Any, count: int) -> List[Dict[str, float]]:
        names, lower, upper = self._space(topology)
        if self.initial_design == "lhs":
            from scipy.stats import qmc
            unit = qmc.LatinHypercube(d=len(names), seed=self.seed).random(count)
        else:
            unit = self.design_rng.random((count, len(names)))
        physical = _from_warped_unit(unit, lower, upper)
        pts = [{name: float(row[idx]) for idx, name in enumerate(names)} for row in physical]
        if not self._use_diagnostic_cbo or not _ACTIVE_ARCHIVE_REF or count < 3:
            return pts
        archive = _ACTIVE_ARCHIVE_REF[0]
        if not archive or not getattr(archive, "records", None):
            return pts
        cands: List[tuple[float, Mapping[str, Any]]] = []
        for rec in archive.records:
            for obs in rec.history.observations:
                if obs.feasible and obs.fom is not None and np.isfinite(obs.fom):
                    cands.append((float(obs.fom), obs.params))
        if not cands:
            return pts
        cands.sort(key=lambda x: x[0], reverse=True)
        idx_map = {n: i for i, n in enumerate(names)}
        n_seed = min(2, len(cands), count - 1)
        seen_donors = set()
        seeded = 0
        for _, dparams in cands:
            sig = tuple(sorted((k, round(float(v), 6)) for k, v in dparams.items() if k in idx_map))
            if not sig or sig in seen_donors:
                continue
            seen_donors.add(sig)
            p = dict(pts[seeded])
            for k, v in dparams.items():
                if k in idx_map:
                    ci = idx_map[k]
                    lo_i, hi_i = float(lower[ci]), float(upper[ci])
                    u_val = float(_to_warped_unit(np.asarray([float(v)]), np.asarray([lo_i]), np.asarray([hi_i]))[0])
                    if seeded > 0:
                        u_val = float(np.clip(u_val + self.design_rng.normal(0.0, 0.04), 0.0, 1.0))
                    p[k] = float(_from_warped_unit(np.asarray([u_val]), np.asarray([lo_i]), np.asarray([hi_i]))[0])
            pts[seeded] = p
            seeded += 1
            if seeded >= n_seed:
                break
        return pts

    # ---- Upgrade 3a: Warped trust-region + 1D coordinate steps + boundary-edge probes ----
    def v2_candidate_pool(self: Any, topology: Any, history: Any = None, margin_mat: np.ndarray | None = None):
        names, lower, upper = self._space(topology)
        d = len(names)
        global_u = self.candidate_rng.random((self.pool_size, d))
        if not self._use_diagnostic_cbo or history is None or not history.observations:
            return names, _from_warped_unit(global_u, lower, upper)
        X_obs = history.get_X(names)
        center_idx = None
        if history.f_best is not None:
            feas_i = [i for i, o in enumerate(history.observations) if o.feasible and np.isfinite(o.fom)]
            if feas_i:
                center_idx = max(feas_i, key=lambda i: history.observations[i].fom)
        elif margin_mat is not None and margin_mat.shape[0] == len(history.observations):
            viols = np.sum(np.maximum(0.0, -margin_mat), axis=1)
            center_idx = int(np.argmin(viols))
        if center_idx is None:
            return names, _from_warped_unit(global_u, lower, upper)
        center_u = _to_warped_unit(X_obs[center_idx], lower, upper)
        low_fr = len(history.observations) >= 10 and _recent_feas_rate(history, 15) < 0.55
        radii = ((0.03, 160), (0.09, 144), (0.20, 112)) if low_fr else ((0.06, 128), (0.16, 128), (0.32, 128))
        blocks = [global_u]
        for radius, cnt in radii:
            blocks.append(np.clip(center_u + self.candidate_rng.normal(0.0, radius, size=(cnt, d)), 0.0, 1.0))
        # 1D coordinate line-search probes around incumbent (±0.05, ±0.12 in warped space)
        coord_rows = []
        for c in range(d):
            for step in (-0.12, -0.05, 0.05, 0.12):
                r = center_u.copy()
                r[c] = float(np.clip(r[c] + step, 0.0, 1.0))
                coord_rows.append(r)
        if coord_rows:
            blocks.append(np.asarray(coord_rows, dtype=float))
        # Boundary-edge probes: snap 1-2 dims toward 0.0 or 1.0
        edge_u = np.repeat(center_u[None, :], 32, axis=0)
        for row_i in range(32):
            k_dims = 1 if row_i < 16 else min(2, d)
            cols = self.candidate_rng.choice(d, size=k_dims, replace=False)
            for c in cols:
                edge_u[row_i, c] = 0.0 if self.candidate_rng.random() < 0.5 else 1.0
        blocks.append(edge_u)
        all_u = np.vstack(blocks)
        return names, _from_warped_unit(all_u, lower, upper)

    # ---- Upgrade 4: GP-gated Hybrid-A2 with near_bound_dims statistical hint ----
    def v2_merged_a1_a2(self: Any, topology, history, gp, remaining_budget, pool_summary, policy_records, build_shortlist_for_af):
        compact_hist = policy_records
        ref_af = self._last_selected_af if self._last_selected_af in AF_NAMES else "EI"
        ref_shortlist, ref_indices = build_shortlist_for_af(ref_af)
        names, lower, upper = self._space(topology)
        fr15 = round(_recent_feas_rate(history, 15), 3)
        near_bound_dims: Dict[str, str] = {}
        if history.f_best is not None:
            feas_obs = [o for o in history.observations if o.feasible and o.fom is not None and np.isfinite(o.fom)]
            if feas_obs:
                best_o = max(feas_obs, key=lambda o: o.fom)
                bu = _to_warped_unit(np.asarray([float(best_o.params[n]) for n in names]), lower, upper)
                for i, n in enumerate(names):
                    if bu[i] <= 0.06:
                        near_bound_dims[n] = "low"
                    elif bu[i] >= 0.94:
                        near_bound_dims[n] = "high"

        system_prefix = (
            (self.domain_context or SHARED_RESURF_CONTEXT) + "\n\n"
            if (self.a1.use_knowledge or self.a1.use_diagnostics)
            else ""
        )
        static_meta: Dict[str, Any] = {}
        if self.a1.use_knowledge and self.domain_context:
            static_meta["parameter_bounds"] = _jsonable(
                {k: [OptimizationHistory._compact_val(v[0]), OptimizationHistory._compact_val(v[1])]
                 for k, v in topology.param_bounds.items()}
            )
            static_meta["active_operators"] = [
                op["operator"] for op in (topology.structure_spec or {}).get("operations", [])
                if "operator" in op
            ]
        payload: Dict[str, Any] = {
            **static_meta,
            "history": compact_hist,
            "evaluations_so_far": history.n_evals,
            "feasible_count": sum(int(o.feasible) for o in history.observations),
            "recent_15_feas_rate": fr15,
            "near_bound_dims": near_bound_dims,
            "feasible_best_fom": OptimizationHistory._compact_val(history.f_best),
            "remaining_budget": int(remaining_budget),
            "steps_until_next_choice": min(self.llm_interval, remaining_budget),
            "gp_summary": OptimizationHistory._compact_val(dict(pool_summary)),
            "current_af": ref_af,
            "current_shortlist": _jsonable(ref_shortlist),
        }
        messages = [
            {
                "role": "system",
                "content": (
                    system_prefix
                    + "You are Action A1+A2 combined (Hybrid-A2). Choose one candidate rank from "
                    "current_shortlist for THIS evaluation and one acquisition function for the NEXT "
                    "iterations. When recent_15_feas_rate < 0.65 OR near_bound_dims is non-empty "
                    "(or you see a clearly superior feasible-region or boundary move missing from "
                    "the shortlist), you MAY emit an optional \"direct_params\" object with exact "
                    "in-bounds values (partial keys patch the best feasible point; omit or null to "
                    "use `pick`). Note: direct_params will be checked by the constraint GP before "
                    "acceptance. Maximize the best feasible score."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Pick integer rank 1..K from `current_shortlist` and one AF from "
                    "{EI, LogEI, PI, UCB, TS, MES, KG}. Return JSON only: "
                    '{"af":"<AF>","pick":<integer 1..K>,"reasoning":"<brief>",'
                    '"direct_params":<optional dict or null>}.\n'
                    f"EVIDENCE={json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}"
                ),
            },
        ]
        selected_af = ref_af
        pick_idx = 0
        fallback = True
        reasoning = "fallback_merged_a1_a2_v21"
        direct_candidate: Optional[Dict[str, float]] = None
        try:
            reply = self.llm.chat_json(messages, temperature=0.0)
            proposed_af = str(reply.get("af", ""))
            if proposed_af in AF_NAMES:
                selected_af = proposed_af
            raw_pick = reply.get("pick")
            if not isinstance(raw_pick, bool) and isinstance(raw_pick, (int, np.integer)):
                cand_rank = int(raw_pick)
                if 1 <= cand_rank <= len(ref_shortlist):
                    pick_idx = cand_rank - 1
                    fallback = proposed_af not in AF_NAMES
            dp = reply.get("direct_params")
            if isinstance(dp, Mapping) and dp:
                bounds_map = {n: (float(lower[i]), float(upper[i])) for i, n in enumerate(names)}
                base_p = None
                if history.f_best is not None:
                    feas_obs = [o for o in history.observations if o.feasible and o.fom is not None and np.isfinite(o.fom)]
                    if feas_obs:
                        base_p = dict(max(feas_obs, key=lambda o: o.fom).params)
                if base_p is None and history.observations:
                    base_p = dict(history.observations[-1].params)
                if base_p is not None:
                    valid_changes = 0
                    cand_p = dict(base_p)
                    for k, v in dp.items():
                        if k in bounds_map and isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(float(v)):
                            lo, hi = bounds_map[k]
                            cand_p[k] = float(np.clip(float(v), lo, hi))
                            valid_changes += 1
                    if valid_changes >= 1 and set(names).issubset(cand_p.keys()):
                        arr = np.asarray([[cand_p[n] for n in names]], dtype=float)
                        if not _dup_mask(arr, history, names, lower, upper, tol=1e-3)[0]:
                            direct_candidate = {n: float(cand_p[n]) for n in names}
            reasoning = str(reply.get("reasoning", ""))
        except Exception as error:
            reasoning = f"{type(error).__name__}:{error}"
        pick_idx = min(max(pick_idx, 0), len(ref_shortlist) - 1)
        self._v2_direct_candidate = direct_candidate
        self.a1.last_decision = {"selected_af": selected_af, "ref_af": ref_af, "reasoning": reasoning, "fallback_used": fallback, "merged": True, "v21": True}
        self.a2.last_decision = {"selected_rank": pick_idx + 1, "reasoning": reasoning, "fallback_used": fallback, "merged": True, "v21": True}
        return selected_af, pick_idx, ref_shortlist, ref_indices

    # ---- Execute v2.1 BO step with GP-gated direct_params acceptance ----
    def v2_bo_step(self: Any, topology: Any, history: Any, iteration: int, total_steps: int) -> None:
        if not self._use_diagnostic_cbo:
            return orig_bo_step(self, topology, history, iteration, total_steps)
        self._v2_direct_candidate = None
        try:
            gp = self._fit_gp(topology, history)
        except ValueError:
            names, lower, upper = self._space(topology)
            rand_vals = _from_warped_unit(self.candidate_rng.random(len(names)), lower, upper)
            selected_params = {name: float(rand_vals[i]) for i, name in enumerate(names)}
            self._evaluate(topology, selected_params, history)
            self._record_decision(history, {"bo_iteration": iteration + 1, "policy": self.policy, "selected_af": "random_fallback", "selected_parameters": selected_params, "fallback_reason": "fewer_than_two_finite_observations"})
            return

        m_keys, m_mat = self._collect_margins(history)
        names, candidates = self._candidate_pool(topology, history=history, margin_mat=m_mat if m_keys else None)
        _, lower_b, upper_b = self._space(topology)
        dup_flags = _dup_mask(candidates, history, names, lower_b, upper_b, tol=1e-3)
        if np.any(~dup_flags):
            candidates = candidates[~dup_flags]
        mean, sigma, covariance = gp.posterior(candidates)
        p_feas_pool = min_margin_pool = limiting_pool = c_gps = None
        if m_keys:
            c_gps = self._fit_constraint_gps(topology, history, m_keys, m_mat)
            p_feas_pool, min_margin_pool, limiting_pool = self._predict_feas_and_margins(c_gps, m_keys, m_mat, candidates)
        pool_summary = self._pool_posterior_summary(mean, sigma)
        if p_feas_pool is not None:
            pool_summary["p_feas_mean"] = float(np.mean(p_feas_pool))
            pool_summary["p_feas_max"] = float(np.max(p_feas_pool))
        policy_records = self._history_records_for_policy(history)
        llm_active_step = (iteration % self.llm_interval == 0)

        if m_keys and history.f_best is None:
            viols = np.sum(np.maximum(0.0, -m_mat), axis=1)
            bonus = np.min(m_mat, axis=1)
            f_best_bo = float(np.max(-viols + 0.05 * np.clip(bonus, -2.0, 1.0)))
        elif m_keys and history.f_best is not None:
            f_best_bo = float(history.f_best)
        else:
            _, f_best_bo = self._gp_targets(history)

        low_fr = len(history.observations) >= 10 and _recent_feas_rate(history, 15) < 0.55
        feas_pow = 2.0 if low_fr else 1.0
        eff_p_feas = np.power(np.clip(p_feas_pool, 0.0, 1.0), feas_pow) if p_feas_pool is not None else None
        cands_unit = _to_warped_unit(candidates, lower_b, upper_b)

        def _diverse_top_k(scores: np.ndarray, k: int) -> np.ndarray:
            order = np.argsort(scores)[::-1]
            if k <= 1:
                return order[:k]
            picked = [int(order[0])]
            min_dist = 0.08 * np.sqrt(max(cands_unit.shape[1], 1))
            for idx in order[1:]:
                idx_i = int(idx)
                if np.all(np.linalg.norm(cands_unit[picked] - cands_unit[idx_i], axis=1) >= min_dist):
                    picked.append(idx_i)
                    if len(picked) >= k:
                        break
            if len(picked) < k:
                for idx in order[1:]:
                    idx_i = int(idx)
                    if idx_i not in picked:
                        picked.append(idx_i)
                        if len(picked) >= k:
                            break
            return np.asarray(picked, dtype=int)

        def _format_shortlist(indices: np.ndarray, af_scores: np.ndarray) -> List[Dict[str, Any]]:
            items = []
            for rank, pool_idx in enumerate(indices, start=1):
                i = int(pool_idx)
                entry: Dict[str, Any] = {
                    "rank": rank,
                    "parameters": {name: float(candidates[i, col]) for col, name in enumerate(names)},
                    "gp_mean": float(mean[i]),
                    "gp_sigma": float(sigma[i]),
                    "acquisition_score": float(af_scores[i]),
                }
                if p_feas_pool is not None:
                    entry["p_feas"] = float(p_feas_pool[i])
                if min_margin_pool is not None and limiting_pool is not None:
                    entry["pred_min_margin"] = float(min_margin_pool[i])
                    entry["pred_limiting_constraint"] = limiting_pool[i]
                items.append(entry)
            return items

        def _build_shortlist_for_af(af_name: str):
            af_scores = compute_acquisition(af_name, mean, sigma, f_best_bo, rng=self.acquisition_rng, covariance=covariance)
            if eff_p_feas is not None:
                if history.f_best is None:
                    sc_norm = (af_scores - np.min(af_scores)) / max(float(np.ptp(af_scores)), 1e-9)
                    af_scores = 0.4 * sc_norm + 0.6 * eff_p_feas
                else:
                    if af_name == "LogEI":
                        af_scores = af_scores + feas_pow * np.log(np.maximum(p_feas_pool, 1e-4))
                    elif af_name in {"EI", "PI", "MES", "KG"}:
                        af_scores = np.maximum(af_scores, 0.0) * eff_p_feas
                    else:
                        y_min_feas = min(float(o.fom) for o in history.observations if o.feasible and np.isfinite(o.fom))
                        af_scores = y_min_feas + (af_scores - y_min_feas) * eff_p_feas
            indices = _diverse_top_k(af_scores, min(self.top_k, len(af_scores)))
            return _format_shortlist(indices, af_scores), indices

        if self.merge_a1_a2 and self._uses_a1() and self._uses_a2() and llm_active_step:
            selected_af, selected_rank, shortlist, shortlist_indices = self._merged_a1_a2(
                topology, history, gp, total_steps - iteration, pool_summary, policy_records, _build_shortlist_for_af
            )
            self._last_selected_af = selected_af
        else:
            if self._uses_a1() and not llm_active_step:
                selected_af = self._last_selected_af
            else:
                selected_af = self._select_af(history, gp, iteration, total_steps, pool_posterior_summary=pool_summary, records_override=policy_records)
                self._last_selected_af = selected_af
            shortlist, shortlist_indices = _build_shortlist_for_af(selected_af)
            selected_rank = 0
            if self._uses_a2() and llm_active_step:
                selected_rank = self.a2.select(history, shortlist, records_override=policy_records)

        selected_pool_index = int(shortlist_indices[selected_rank])
        pick_params = {name: float(candidates[selected_pool_index, col]) for col, name in enumerate(names)}
        direct_cand = self._v2_direct_candidate
        direct_status = "none"
        used_direct = False
        if direct_cand is not None:
            dx = np.asarray([[direct_cand[n] for n in names]], dtype=float)
            dx_u = _to_warped_unit(dx[0], lower_b, upper_b)
            near_b = bool(np.any((dx_u <= 0.05) | (dx_u >= 0.95)))
            if c_gps is not None and m_keys:
                d_pf, d_mm, _ = self._predict_feas_and_margins(c_gps, m_keys, m_mat, dx)
                dpf = float(d_pf[0])
                dmm = float(d_mm[0])
                ppf = float(p_feas_pool[selected_pool_index]) if p_feas_pool is not None else 0.5
                pmm = float(min_margin_pool[selected_pool_index]) if min_margin_pool is not None else 0.0
                if history.f_best is None:
                    ok_gate = (dpf >= ppf - 0.10) or (dmm >= pmm - 0.10)
                else:
                    ok_gate = low_fr or (dpf >= 0.45) or (near_b and dpf >= 0.25)
            else:
                ok_gate = True
                dpf = 1.0
            if ok_gate:
                selected_params = dict(direct_cand)
                used_direct = True
                direct_status = f"accepted(pf={dpf:.2f})"
            else:
                selected_params = pick_params
                direct_status = f"rejected_low_pf(pf={dpf:.2f})"
        else:
            selected_params = pick_params

        self._evaluate(topology, selected_params, history)
        self._record_decision(history, {
            "bo_iteration": iteration + 1,
            "policy": self.policy,
            "selected_af": selected_af,
            "llm_active_step": llm_active_step,
            "candidate_pool_size": int(candidates.shape[0]),
            "shortlist_size": len(shortlist),
            "shortlist": shortlist,
            "selected_rank": selected_rank + 1,
            "selected_parameters": selected_params,
            "hybrid_direct": used_direct,
            "hybrid_direct_status": direct_status,
            "low_fr_sharpened": low_fr,
            "a1": self.a1.last_decision if self._uses_a1() and llm_active_step else None,
            "a2": self.a2.last_decision if self._uses_a2() and llm_active_step else None,
            "pool_posterior_summary": pool_summary,
        })

    PaperOptimizer._initial_points = v2_initial_points
    PaperOptimizer._candidate_pool = v2_candidate_pool
    PaperOptimizer._merged_a1_a2 = v2_merged_a1_a2
    PaperOptimizer._bo_step = v2_bo_step

    # ---- Upgrade 6: Smart outer budget + runner-up sprint + stagnation bailout ----
    orig_run_loop = tl.run_domain_topology_loop

    def v2_run_domain_topology_loop(domain, **kwargs):
        if kwargs.get("inner_policy") != "plmabo" or kwargs.get("d2_mode", "llm") != "llm" or not kwargs.get("enable_d3", True):
            return orig_run_loop(domain, **kwargs)
        orig_probe = PaperOptimizer.run_probe
        orig_resume = PaperOptimizer.resume_refinement
        orig_eval = PaperOptimizer._evaluate
        orig_append = tl.TopologyArchive.append
        base_n_brief = int(kwargs.get("n_brief", 30))
        tot_b = int(kwargs.get("total_budget", 150))
        state = {"d_t1": None, "probe_idx": 0, "sprint_done": False, "used": 0}

        def wrapped_eval(self_opt, topology, params, history):
            state["used"] += 1
            return orig_eval(self_opt, topology, params, history)

        def wrapped_probe(self_opt, topology, n_evals):
            state["probe_idx"] += 1
            if state["probe_idx"] == 1:
                state["d_t1"] = topology.dim
                self_opt._last_selected_af = "EI"
                self_opt.gp_hedge_gains = {name: 0.0 for name in AF_NAMES}
                hist = OptimizationHistory()
                n_init = min(self_opt.n_init, n_evals)
                for p in self_opt._initial_points(topology, n_init):
                    self_opt._evaluate(topology, p, hist)
                n_bo = n_evals - n_init
                for it in range(n_bo):
                    self_opt._bo_step(topology, hist, it, n_bo)
                    if hist.n_evals >= 18 and hist.f_best is not None:
                        if sum(1 for o in hist.observations if o.feasible) >= 10:
                            prev_obs = [o.fom for o in hist.observations[:-8] if o.feasible and o.fom is not None and np.isfinite(o.fom)]
                            if prev_obs and (float(hist.f_best) - max(prev_obs)) / max(abs(max(prev_obs)), 1e-9) < 0.005:
                                break
                return hist
            d_base = state["d_t1"] or topology.dim
            extra_dim = int(round(1.5 * max(topology.dim - d_base, 0)))
            target = min(max(n_evals, base_n_brief + extra_dim), 42)
            rem = tot_b - state["used"]
            actual = max(n_evals, min(target, rem - 55)) if rem >= n_evals + 55 else min(n_evals, rem)
            hist = orig_probe(self_opt, topology, actual)
            rem_after = tot_b - state["used"]
            if sum(1 for o in hist.observations if o.feasible) < 16 and rem_after >= 55:
                hist = orig_resume(self_opt, topology, hist, min(8, rem_after - 45))
            return hist

        def _refine_with_bailout(self_opt, primary_rec, alt_rec, n_rem_evals):
            if n_rem_evals <= 0:
                return
            if alt_rec is None or n_rem_evals < 40 or alt_rec.history.n_evals > 55:
                primary_rec.history = orig_resume(self_opt, primary_rec.topology, primary_rec.history, n_rem_evals)
                primary_rec.f_best = primary_rec.history.f_best
                primary_rec.surface_fields = primary_rec.history.get_surface_fields()
                return
            # Step through primary in chunks checking 25-eval stagnation bailout
            best_so_far = float(primary_rec.f_best) if primary_rec.f_best is not None else float("-inf")
            no_imp = 0
            # Restore primary's last AF cleanly without resetting iteration % llm_interval!
            if self_opt.merge_a1_a2 and self_opt._uses_a1() and self_opt._uses_a2():
                self_opt._last_selected_af = next(
                    (d["selected_af"] for d in reversed(primary_rec.history.decision_log) if d.get("selected_af") in AF_NAMES),
                    "EI",
                )
            for ref_it in range(n_rem_evals):
                prev_best = best_so_far
                self_opt._bo_step(primary_rec.topology, primary_rec.history, ref_it, n_rem_evals)
                cur_best = float(primary_rec.history.f_best) if primary_rec.history.f_best is not None else float("-inf")
                if cur_best > prev_best + 1e-6 * max(abs(prev_best), 1.0):
                    best_so_far = cur_best
                    no_imp = 0
                else:
                    no_imp += 1
                done = ref_it + 1
                if no_imp >= 25 and (n_rem_evals - done) >= 25:
                    primary_rec.f_best = primary_rec.history.f_best
                    primary_rec.surface_fields = primary_rec.history.get_surface_fields()
                    left = n_rem_evals - done
                    alt_rec.history = orig_resume(self_opt, alt_rec.topology, alt_rec.history, left)
                    alt_rec.f_best = alt_rec.history.f_best
                    alt_rec.surface_fields = alt_rec.history.get_surface_fields()
                    return
            primary_rec.f_best = primary_rec.history.f_best
            primary_rec.surface_fields = primary_rec.history.get_surface_fields()

        def wrapped_resume(self_opt, topology, history, n_evals):
            arch = _ACTIVE_ARCHIVE_REF[0] if _ACTIVE_ARCHIVE_REF else None
            if (not state["sprint_done"]) and arch is not None and len(arch.records) >= 2 and n_evals >= 55:
                state["sprint_done"] = True
                winner_rec = next((r for r in arch.records if r.topology.type_id == topology.type_id), None)
                if winner_rec is not None:
                    w_val = float(winner_rec.f_best) if winner_rec.f_best is not None else float("-inf")
                    runners = [
                        r for r in arch.records
                        if r.topology.type_id != topology.type_id
                        and r.history.n_evals <= 48
                        and (r.topology.dim > winner_rec.topology.dim or (r.f_best is not None and w_val > 0 and float(r.f_best) >= 0.80 * w_val))
                    ]
                    if runners:
                        best_runner = max(runners, key=lambda r: (r.topology.dim > winner_rec.topology.dim, float(r.f_best) if r.f_best is not None else float("-inf")))
                        sprint_n = 20
                        best_runner.history = orig_resume(self_opt, best_runner.topology, best_runner.history, sprint_n)
                        best_runner.f_best = best_runner.history.f_best
                        best_runner.surface_fields = best_runner.history.get_surface_fields()
                        r_val = float(best_runner.f_best) if best_runner.f_best is not None else float("-inf")
                        chosen, other = (best_runner, winner_rec) if r_val >= w_val else (winner_rec, best_runner)
                        _refine_with_bailout(self_opt, chosen, other, n_evals - sprint_n)
                        return winner_rec.history
            return orig_resume(self_opt, topology, history, n_evals)

        def wrapped_append(self_arch, rec):
            _ACTIVE_ARCHIVE_REF.clear()
            _ACTIVE_ARCHIVE_REF.append(self_arch)
            return orig_append(self_arch, rec)

        PaperOptimizer._evaluate = wrapped_eval
        PaperOptimizer.run_probe = wrapped_probe
        PaperOptimizer.resume_refinement = wrapped_resume
        tl.TopologyArchive.append = wrapped_append
        _ACTIVE_ARCHIVE_REF.clear()
        try:
            return orig_run_loop(domain, **kwargs)
        finally:
            PaperOptimizer._evaluate = orig_eval
            PaperOptimizer.run_probe = orig_probe
            PaperOptimizer.resume_refinement = orig_resume
            tl.TopologyArchive.append = orig_append
            _ACTIVE_ARCHIVE_REF.clear()

    tl.run_domain_topology_loop = v2_run_domain_topology_loop
