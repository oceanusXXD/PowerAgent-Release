"""Allocate the shared simulation budget across structures."""
from .optimizer import AF_NAMES


def probe(optimizer, topology, n_evals, n_brief, budget):
    archive = optimizer.archive
    if not archive.records:
        return optimizer.run_probe(topology, n_evals, first=True)
    d_base = archive.records[0].topology.dim or topology.dim
    extra = round(1.5 * max(topology.dim - d_base, 0))
    target = min(max(n_evals, n_brief + extra), 42)
    remaining = budget.remaining
    actual = max(n_evals, min(target, remaining - 55)) if remaining >= n_evals + 55 else min(n_evals, remaining)
    history = optimizer.run_probe(topology, actual)
    if sum(o.feasible for o in history.observations) < 16 and budget.remaining >= 55:
        optimizer.resume_refinement(topology, history, min(8, budget.remaining - 45))
    return history


def _refine_with_bailout(optimizer, primary_rec, alt_rec, n_rem_evals):
    if n_rem_evals <= 0:
        return
    if alt_rec is None or n_rem_evals < 40 or alt_rec.history.n_evals > 55:
        primary_rec.history = optimizer.resume_refinement(primary_rec.topology, primary_rec.history, n_rem_evals)
        primary_rec.f_best = primary_rec.history.f_best
        primary_rec.surface_fields = primary_rec.history.get_surface_fields()
        return
    # Step through primary in chunks checking 25-eval stagnation bailout
    best_so_far = float(primary_rec.f_best) if primary_rec.f_best is not None else float("-inf")
    no_imp = 0
    # Restore primary's last AF cleanly without resetting iteration % llm_interval!
    optimizer._last_selected_af = next(
        (d["selected_af"] for d in reversed(primary_rec.history.decision_log) if d.get("selected_af") in AF_NAMES),
        "EI",
    )
    for ref_it in range(n_rem_evals):
        prev_best = best_so_far
        optimizer._bo_step(primary_rec.topology, primary_rec.history, ref_it, n_rem_evals)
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
            alt_rec.history = optimizer.resume_refinement(alt_rec.topology, alt_rec.history, left)
            alt_rec.f_best = alt_rec.history.f_best
            alt_rec.surface_fields = alt_rec.history.get_surface_fields()
            return
    primary_rec.f_best = primary_rec.history.f_best
    primary_rec.surface_fields = primary_rec.history.get_surface_fields()

def refine(optimizer, topology, history, n_evals):
    arch = optimizer.archive
    if len(arch.records) >= 2 and n_evals >= 55:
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
                best_runner.history = optimizer.resume_refinement(best_runner.topology, best_runner.history, sprint_n)
                best_runner.f_best = best_runner.history.f_best
                best_runner.surface_fields = best_runner.history.get_surface_fields()
                r_val = float(best_runner.f_best) if best_runner.f_best is not None else float("-inf")
                chosen, other = (best_runner, winner_rec) if r_val >= w_val else (winner_rec, best_runner)
                _refine_with_bailout(optimizer, chosen, other, n_evals - sprint_n)
                return winner_rec.history
    return optimizer.resume_refinement(topology, history, n_evals)
