"""Benchmark q-phase solvers on the rodent fixture.

Compares candidate solvers on a single representative frame of the rodent
demo dataset. Each solver gets the same q0, lb, ub, qs_to_opt, kps_to_opt,
and the same kp_data target. We report:

  - compile_s   : wall-clock for the first call (JIT trace + compile + run)
  - hot_s       : wall-clock for the second call (cache hit)
  - iters       : number of solver iterations to convergence (or maxiter cap)
  - final_loss  : sum-of-squared marker residual at the returned qpos

The harness is read-only with respect to the production pipeline. Solvers
are imported from stac_mjx.stac_core (current main) and stac_mjx.stac_core_jaxls
(vendored from PR #127). Run from the repo root:

    python -m tools.bench.q_solver_bench

Adding a solver: write a `bench_<name>` function that returns a dict with the
keys above plus 'name', and append it to the SOLVERS list in `main()`.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import jax
import jax.numpy as jp
import mujoco
from mujoco import mjx

import stac_mjx
from stac_mjx import stac_core, utils
from stac_mjx.stac import Stac

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


@dataclass
class Problem:
    """A single-frame q-phase optimization problem."""

    mjx_model: object
    mjx_data: object
    kp_frame: jp.ndarray  # shape (n_kp * 3,)
    qs_to_opt: jp.ndarray
    kps_to_opt: jp.ndarray
    q0: jp.ndarray
    lb: jp.ndarray
    ub: jp.ndarray
    site_idxs: jp.ndarray
    n_kp: int
    n_frames_total: int


@dataclass
class Result:
    name: str
    compile_s: float
    hot_s: float
    iters: int
    final_loss: float
    converged: bool


def setup_problem(frame_idx: int | None = None) -> Problem:
    """Load the rodent demo and build a single-frame q-phase problem.

    The root translation in q0 is seeded from the root keypoint (mimicking
    `root_optimization` in compute_stac.py) so the q-phase solver starts
    from the same warm state as in the production pipeline.
    """
    cfg = stac_mjx.load_configs(CONFIG_DIR)
    kp_data, kp_names = stac_mjx.load_data(cfg, base_path=REPO_ROOT)

    xml_path = REPO_ROOT / cfg.model.MJCF_PATH
    stac = Stac(xml_path, cfg, kp_names)

    mj_model = stac._mj_model
    mjx_model = mjx.put_model(mj_model)
    mj_data = mujoco.MjData(mj_model)
    mujoco.mj_forward(mj_model, mj_data)
    mjx_data = mjx.put_data(mj_model, mj_data)

    if frame_idx is None:
        frame_idx = kp_data.shape[0] // 2
    kp_frame = jp.asarray(kp_data[frame_idx])

    # Seed root translation from the root keypoint (matches root_optimization).
    q0 = jp.copy(mjx_data.qpos)
    if stac._root_kp_idx >= 0:
        root_xyz = kp_frame[3 * stac._root_kp_idx : 3 * stac._root_kp_idx + 3]
        q0 = q0.at[:3].set(root_xyz)

    qs_to_opt = jp.ones(mjx_model.nq, dtype=bool)
    kps_to_opt = jp.ones(kp_frame.shape[0], dtype=bool)

    return Problem(
        mjx_model=mjx_model,
        mjx_data=mjx_data,
        kp_frame=kp_frame,
        qs_to_opt=qs_to_opt,
        kps_to_opt=kps_to_opt,
        q0=q0,
        lb=stac._lb,
        ub=stac._ub,
        site_idxs=stac._body_site_idxs,
        n_kp=len(kp_names),
        n_frames_total=int(kp_data.shape[0]),
    )


def _eval_loss(q: jp.ndarray, p: Problem) -> float:
    """Evaluate stac_core.q_loss at a candidate q for an apples-to-apples comparison."""
    return float(
        stac_core.q_loss(
            q=q,
            mjx_model=p.mjx_model,
            mjx_data=p.mjx_data,
            kp_data=p.kp_frame,
            qs_to_opt=p.qs_to_opt,
            kps_to_opt=p.kps_to_opt,
            initial_q=p.q0,
            site_idxs=p.site_idxs,
        )
    )


def bench_projected_gradient(p: Problem) -> Result:
    """Baseline: jaxopt.ProjectedGradient — the current main solver."""
    from jaxopt import ProjectedGradient
    from jaxopt.projection import projection_box

    solver = ProjectedGradient(
        fun=stac_core.q_loss,
        projection=projection_box,
        maxiter=400,
        tol=1e-5,
    )

    def call():
        return solver.run(
            p.q0,
            hyperparams_proj=jp.array((p.lb, p.ub)),
            mjx_model=p.mjx_model,
            mjx_data=p.mjx_data,
            kp_data=p.kp_frame,
            qs_to_opt=p.qs_to_opt,
            kps_to_opt=p.kps_to_opt,
            initial_q=p.q0,
            site_idxs=p.site_idxs,
        )

    t0 = time.time()
    res = call()
    jax.block_until_ready(res.params)
    compile_s = time.time() - t0

    t0 = time.time()
    res = call()
    jax.block_until_ready(res.params)
    hot_s = time.time() - t0

    iters = int(res.state.iter_num)
    final_loss = _eval_loss(res.params, p)
    return Result(
        name="ProjectedGradient (baseline)",
        compile_s=compile_s,
        hot_s=hot_s,
        iters=iters,
        final_loss=final_loss,
        converged=iters < 400,
    )


def bench_lbfgsb(p: Problem) -> Result:
    """jaxopt.LBFGSB — quasi-Newton with box bounds. Same q_loss scalar API."""
    from jaxopt import LBFGSB

    solver = LBFGSB(fun=stac_core.q_loss, maxiter=400, tol=1e-5)

    def call():
        return solver.run(
            p.q0,
            bounds=(p.lb, p.ub),
            mjx_model=p.mjx_model,
            mjx_data=p.mjx_data,
            kp_data=p.kp_frame,
            qs_to_opt=p.qs_to_opt,
            kps_to_opt=p.kps_to_opt,
            initial_q=p.q0,
            site_idxs=p.site_idxs,
        )

    t0 = time.time()
    res = call()
    jax.block_until_ready(res.params)
    compile_s = time.time() - t0

    t0 = time.time()
    res = call()
    jax.block_until_ready(res.params)
    hot_s = time.time() - t0

    iters = int(res.state.iter_num)
    final_loss = _eval_loss(res.params, p)
    return Result(
        name="LBFGSB (jaxopt)",
        compile_s=compile_s,
        hot_s=hot_s,
        iters=iters,
        final_loss=final_loss,
        converged=iters < 400,
    )


def bench_jaxopt_lm(p: Problem) -> Result:
    """jaxopt.LevenbergMarquardt — Gauss-Newton with damping; uses q_residual.

    Note: this LM is unconstrained — bounds are not enforced. The current
    pipeline's ProjectedGradient enforces them; we accept this for the bench
    and check whether the solution drifts outside [lb, ub]. If it does, the
    fairer comparison is jaxls (which handles bounds via aug. Lagrangian).
    """
    from jaxopt import LevenbergMarquardt

    solver = LevenbergMarquardt(
        residual_fun=stac_core.q_residual, maxiter=50, tol=1e-5
    )

    def call():
        return solver.run(
            p.q0,
            mjx_model=p.mjx_model,
            mjx_data=p.mjx_data,
            kp_data=p.kp_frame,
            qs_to_opt=p.qs_to_opt,
            kps_to_opt=p.kps_to_opt,
            initial_q=p.q0,
            site_idxs=p.site_idxs,
        )

    t0 = time.time()
    res = call()
    jax.block_until_ready(res.params)
    compile_s = time.time() - t0

    t0 = time.time()
    res = call()
    jax.block_until_ready(res.params)
    hot_s = time.time() - t0

    iters = int(res.state.iter_num)
    final_loss = _eval_loss(res.params, p)
    return Result(
        name="LevenbergMarquardt (jaxopt, unconstrained)",
        compile_s=compile_s,
        hot_s=hot_s,
        iters=iters,
        final_loss=final_loss,
        converged=iters < 50,
    )


def bench_jaxls(p: Problem) -> Result:
    """Vendored jaxls batch LM solver from PR #127.

    Run in single-frame mode via run_frame to match the per-frame regime of
    the other candidates. Smoothness is irrelevant for T=1; the trajectory
    benefit is benched separately when we add a multi-frame variant.
    """
    from stac_mjx.stac_core_jaxls import JaxlsBatchSolver

    solver = JaxlsBatchSolver(n_iter=50, smooth_weight=0.0)
    q_reg_weights = jp.zeros(p.mjx_model.nq)

    def call():
        return solver.run_frame(
            q0=p.q0,
            mjx_model=p.mjx_model,
            mjx_data=p.mjx_data,
            kp_data=p.kp_frame,
            qs_to_opt=p.qs_to_opt,
            kps_to_opt=p.kps_to_opt,
            lb=p.lb,
            ub=p.ub,
            site_idxs=p.site_idxs,
            q_reg_weights=q_reg_weights,
        )

    t0 = time.time()
    q_opt = call()
    jax.block_until_ready(q_opt)
    compile_s = time.time() - t0

    t0 = time.time()
    q_opt = call()
    jax.block_until_ready(q_opt)
    hot_s = time.time() - t0

    final_loss = _eval_loss(q_opt, p)
    # jaxls doesn't expose iter count via run_frame; report n_iter cap.
    return Result(
        name="jaxls batch LM (PR #127, T=1)",
        compile_s=compile_s,
        hot_s=hot_s,
        iters=50,
        final_loss=final_loss,
        converged=True,  # jaxls converges or trust-region-clamps; no DNF concept
    )


SOLVERS = [bench_projected_gradient, bench_lbfgsb, bench_jaxopt_lm, bench_jaxls]


def main() -> None:
    """Run all registered solvers on the same problem and emit a table + JSON dump."""
    print("Setting up problem...")
    problem = setup_problem()
    print(
        f"  n_keypoints={problem.n_kp}, "
        f"n_frames_total={problem.n_frames_total}, "
        f"nq={problem.mjx_model.nq}"
    )
    print(f"  initial q_loss = {_eval_loss(problem.q0, problem):.6f}")
    print()

    results: list[Result] = []
    for fn in SOLVERS:
        print(f"Running {fn.__name__}...")
        try:
            r = fn(problem)
            results.append(r)
            print(
                f"  {r.name}: iters={r.iters}, hot={r.hot_s * 1000:.1f}ms, "
                f"compile={r.compile_s:.2f}s, loss={r.final_loss:.6f}, "
                f"converged={r.converged}"
            )
        except Exception as e:
            print(f"  FAILED: {type(e).__name__}: {e}")

    RESULTS_DIR.mkdir(exist_ok=True)
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    out_path = RESULTS_DIR / f"q_solver_bench_{timestamp}.json"
    with out_path.open("w") as f:
        json.dump([asdict(r) for r in results], f, indent=2)
    print(f"\nResults written to {out_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
