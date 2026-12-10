"""Benchmark of sbmlsim-core, AMICI and RoadRunner in pyPESTO.

Runs the objective evaluations, a multi-start optimization, the sampling
and the profiles of a PEtab problem with each simulator, optimizer and
engine and writes the results as JSON::

    python benchmark.py <problem.yaml> <results.json> [--n-starts 100]
        [--evaluations-only] [--sampling] [--profiles]

All simulators integrate with the same tolerances. The multi-start
optimizations start from the same points, the samplers from the same
point with the same seed, and the profiles from the same optimum.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np

import pypesto
import pypesto.engine
import pypesto.optimize as optimize
import pypesto.petab
import pypesto.profile as profile
import pypesto.sample as sample

RTOL = 1e-8
ATOL = 1e-12


def create_problem(yaml: str, simulator: str, **kwargs) -> pypesto.Problem:
    """Create the pyPESTO problem of a simulator, at the tolerances."""
    # the AMICI model of the problem, by the names of its directories
    model_name = re.sub(
        r"\W", "_", "_".join(Path(yaml).resolve().parts[-3:-1])
    )
    importer = pypesto.petab.PetabImporter.from_yaml(
        yaml, simulator_type=simulator, model_name=model_name
    )
    if simulator == "sbmlsim":
        kwargs.update(relative_tolerance=RTOL, absolute_tolerance=ATOL)
    problem = importer.create_problem(**kwargs)
    # the objective of the simulator, without the priors of the problem
    objective = simulator_objective(problem)
    if simulator == "amici":
        objective.amici_solver.set_relative_tolerance(RTOL)
        objective.amici_solver.set_absolute_tolerance(ATOL)
    elif simulator == "roadrunner":
        objective.solver_options["relative_tolerance"] = RTOL
        objective.solver_options["absolute_tolerance"] = ATOL
        # no sensitivities: forward differences of the objective
        problem.objective = pypesto.objective.FD(
            problem.objective, grad=True, hess=False, method="forward"
        )
    nominal = np.asarray(importer.petab_problem.x_nominal_scaled)
    return problem, problem.get_reduced_vector(nominal)


def simulator_objective(problem: pypesto.Problem):
    """Get the objective of the simulator of a problem, without priors."""
    objective = problem.objective
    return getattr(objective, "_objectives", [objective])[0]


def time_call(objective, x, sensi_orders: tuple, repeats: int) -> float:
    """Get the mean time of a call of an objective in milliseconds."""
    objective(x, sensi_orders=sensi_orders)
    start = time.perf_counter()
    for _ in range(repeats):
        objective(x, sensi_orders=sensi_orders)
    return (time.perf_counter() - start) / repeats * 1e3


def report(row: dict) -> None:
    """Write a row of the results to the standard output."""
    sys.stdout.write(json.dumps(row) + "\n")
    sys.stdout.flush()


def evaluations(yaml: str, repeats: int) -> list[dict]:
    """Time the objective function and its gradient at the nominal point."""
    rows = []
    for simulator, kwargs in [
        ("amici", {}),
        ("roadrunner", {}),
        ("sbmlsim", {"threads": 1}),
        ("sbmlsim", {}),
    ]:
        row = {
            "simulator": simulator,
            "threads": kwargs.get("threads", os.cpu_count())
            if simulator == "sbmlsim"
            else 1,
        }
        try:
            problem, x = create_problem(yaml, simulator, **kwargs)
            objective = problem.objective
            row["fval"] = float(objective(x))
            row["fun_ms"] = time_call(objective, x, (0,), repeats)
            row["fun_grad_ms"] = time_call(objective, x, (0, 1), repeats)
        except Exception as e:  # a simulator which fails on the problem
            row["error"] = f"{type(e).__name__}: {e}"[:200]
        report(row)
        rows.append(row)
    return rows


def multistart(
    yaml: str, n_starts: int, seed: int, optimizers: list[str] | None = None
) -> list[dict]:
    """Run a multi-start optimization with every simulator and engine.

    ``optimizers`` restricts the runs to the optimizers of these names.
    """
    n_cpus = os.cpu_count()
    fides = "fides"
    trf = "scipy_ls_trf"
    rust = "sbmlsim"
    setups = [
        ("amici", fides, pypesto.engine.MultiProcessEngine(n_procs=n_cpus)),
        ("sbmlsim", fides, pypesto.engine.SingleCoreEngine()),
        # one pool of all CPUs per process: the CPUs are oversubscribed
        ("sbmlsim", fides, pypesto.engine.MultiProcessEngine(n_procs=n_cpus)),
        ("sbmlsim", fides, pypesto.engine.SbmlsimEngine()),
        # the trust region of scipy in python and of sbmlsim-core in Rust,
        # whose starts run in one call of sbmlsim-core
        ("amici", trf, pypesto.engine.MultiProcessEngine(n_procs=n_cpus)),
        ("sbmlsim", trf, pypesto.engine.SbmlsimEngine()),
        ("sbmlsim", rust, pypesto.engine.SingleCoreEngine()),
        ("sbmlsim", rust, pypesto.engine.SbmlsimEngine()),
    ]
    if optimizers is not None:
        setups = [setup for setup in setups if setup[1] in optimizers]
    x_guesses = None
    rows = []
    for simulator, optimizer_name, engine in setups:
        try:
            problem, _ = create_problem(yaml, simulator)
        except Exception as e:  # a simulator which fails on the problem
            row = {
                "simulator": simulator,
                "optimizer": optimizer_name,
                "engine": type(engine).__name__,
                "error": f"{type(e).__name__}: {e}"[:200],
            }
            report(row)
            rows.append(row)
            continue
        if x_guesses is None:
            rng = np.random.default_rng(seed)
            x_guesses = rng.uniform(
                problem.lb, problem.ub, size=(n_starts, problem.dim)
            )
        problem.set_x_guesses(
            [
                problem.get_full_vector(x, problem.x_fixed_vals)
                for x in x_guesses
            ]
        )
        if optimizer_name == fides:
            optimizer = optimize.FidesOptimizer(
                options={"maxiter": 1000}, verbose=logging.ERROR
            )
        elif optimizer_name == trf:
            # the algorithm of the trust region of sbmlsim-core: its
            # subproblem solved exactly, its tolerances and its evaluations
            # (100 per parameter)
            optimizer = optimize.ScipyOptimizer(
                method="ls_trf", tol=1e-8, options={"tr_solver": "exact"}
            )
            if simulator == "amici":
                # the residuals of the estimated noise parameters
                objective = simulator_objective(problem)
                objective.amici_model.set_add_sigma_residuals(True)
        else:
            optimizer = optimize.SbmlsimOptimizer({"max_iterations": 1000})
        start = time.perf_counter()
        try:
            result = optimize.minimize(
                problem=problem,
                optimizer=optimizer,
                n_starts=n_starts,
                engine=engine,
                progress_bar=False,
            )
        except ValueError as e:  # an optimizer which refuses the problem
            row = {
                "simulator": simulator,
                "optimizer": optimizer_name,
                "engine": type(engine).__name__,
                "error": str(e)[:200],
            }
            report(row)
            rows.append(row)
            continue
        wall = time.perf_counter() - start
        if optimizer_name == trf:
            # the function value of pyPESTO's least squares optimizers is
            # half the sum of the squares of the residuals
            fvals = np.array(
                [
                    problem.objective(r.x[problem.x_free_indices])
                    if r.x is not None
                    else np.inf
                    for r in result.optimize_result.list
                ]
            )
        else:
            fvals = np.array(result.optimize_result.fval, dtype=float)
        best = float(np.nanmin(fvals))
        processes, threads = 1, 1
        if isinstance(engine, pypesto.engine.MultiProcessEngine):
            processes = min(engine.n_procs, n_starts)
        if simulator == "sbmlsim":
            objective = simulator_objective(problem)
            threads = objective.fit_problem.threads
            if isinstance(engine, pypesto.engine.SbmlsimEngine):
                if optimizer_name == rust:
                    processes, threads = 1, n_cpus
                else:
                    processes, threads = engine.split(objective, n_starts)
        row = {
            "simulator": simulator,
            "optimizer": optimizer_name,
            "engine": type(engine).__name__,
            "processes": processes,
            "threads": threads,
            "wall_s": wall,
            "best_fval": best,
            "converged": int(np.sum(fvals < best + 0.1)),
            # the evaluations of the objective function or of the residuals
            "n_fval": int(
                np.sum(result.optimize_result.n_fval)
                + np.sum(result.optimize_result.n_res)
            ),
            "n_grad": int(
                np.sum(result.optimize_result.n_grad)
                + np.sum(result.optimize_result.n_sres)
            ),
        }
        report(row)
        rows.append(row)
    return rows


def sampling(yaml: str, n_samples: int, seed: int) -> list[dict]:
    """Sample the posterior with every simulator, one by one or as batches.

    Parallel tempering of adaptive Metropolis chains and the ensemble of
    emcee, from the nominal point. With sbmlsim-core, the samplers evaluate
    the proposals of all chains (the walkers of emcee) as one batch, on the
    threads of sbmlsim-core; one by one is the call per proposal of any
    objective.
    """
    n_cpus = os.cpu_count()
    setups = [
        ("amici", 1, False),
        ("sbmlsim", 1, False),
        ("sbmlsim", n_cpus, False),
        ("sbmlsim", n_cpus, True),
    ]
    rows = []
    for name in ("parallel_tempering", "emcee"):
        for simulator, threads, batch in setups:
            kwargs = {"threads": threads} if simulator == "sbmlsim" else {}
            problem, x = create_problem(yaml, simulator, **kwargs)
            np.random.seed(seed)
            if name == "parallel_tempering":
                n_chains = 2 * n_cpus
                sampler = sample.ParallelTemperingSampler(
                    internal_sampler=sample.AdaptiveMetropolisSampler(),
                    n_chains=n_chains,
                    options={"show_progress": False},
                )
                sampler.initialize(problem, x)
                if not batch:
                    sampler._evaluates_together = lambda: False
                n_evaluations = n_samples * n_chains
                start = time.perf_counter()
                sampler.sample(n_samples)
            else:
                n_walkers = 2 * n_cpus
                sampler = sample.EmceeSampler(
                    nwalkers=n_walkers,
                    sampler_args={} if batch else {"vectorize": False},
                    run_args={"progress": False},
                )
                sampler.initialize(problem, x)
                n_evaluations = n_samples * n_walkers
                start = time.perf_counter()
                sampler.sample(n_samples)
            wall = time.perf_counter() - start
            trace = sampler.get_samples().trace_neglogpost
            row = {
                "sampler": name,
                "simulator": simulator,
                "threads": threads,
                "batch": batch,
                "samples": n_samples,
                "evaluations": n_evaluations,
                "wall_s": wall,
                "evaluations_per_s": n_evaluations / wall,
                "best_neglogpost": float(np.nanmin(trace)),
            }
            report(row)
            rows.append(row)
    return rows


def profiles(yaml: str) -> list[dict]:
    """Profile every parameter with every simulator and engine.

    The profiles of a simulator start at its optimum of fides from the
    nominal point. The profile of every parameter is one task of the engine.
    """
    n_cpus = os.cpu_count()
    optimizer = optimize.FidesOptimizer(
        options={"maxiter": 1000}, verbose=logging.ERROR
    )
    setups = [
        ("amici", pypesto.engine.MultiProcessEngine(n_procs=n_cpus)),
        ("sbmlsim", pypesto.engine.MultiProcessEngine(n_procs=n_cpus)),
        ("sbmlsim", pypesto.engine.SbmlsimEngine()),
    ]
    rows = []
    for simulator, engine in setups:
        problem, x = create_problem(yaml, simulator)
        problem.set_x_guesses(
            [problem.get_full_vector(x, problem.x_fixed_vals)]
        )
        result = optimize.minimize(
            problem=problem,
            optimizer=optimizer,
            n_starts=1,
            progress_bar=False,
        )
        if result.optimize_result[0].x is None:
            row = {
                "simulator": simulator,
                "engine": type(engine).__name__,
                "error": result.optimize_result[0].message[:200],
            }
            report(row)
            rows.append(row)
            continue
        start = time.perf_counter()
        result = profile.parameter_profile(
            problem=problem,
            result=result,
            optimizer=optimizer,
            engine=engine,
            progress_bar=False,
        )
        wall = time.perf_counter() - start
        points = sum(
            len(p.x_path[0]) for p in result.profile_result.list[0] if p
        )
        processes, threads = min(n_cpus, problem.dim), 1
        if simulator == "sbmlsim":
            objective = simulator_objective(problem)
            threads = objective.fit_problem.threads
            if isinstance(engine, pypesto.engine.SbmlsimEngine):
                processes, threads = engine.split(objective, problem.dim)
        row = {
            "simulator": simulator,
            "engine": type(engine).__name__,
            "processes": processes,
            "threads": threads,
            "parameters": problem.dim,
            "points": points,
            "wall_s": wall,
        }
        report(row)
        rows.append(row)
    return rows


def cpu_name() -> str:
    """Get the name of the CPU."""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def main():
    """Run the benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("yaml")
    parser.add_argument("output")
    parser.add_argument("--n-starts", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--evaluations-only",
        action="store_true",
        help="time the objective only, without a multi-start optimization",
    )
    parser.add_argument(
        "--sampling",
        action="store_true",
        help="time parallel tempering and emcee",
    )
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument(
        "--optimizers",
        nargs="+",
        choices=["fides", "scipy_ls_trf", "sbmlsim"],
        help="the optimizers of the multi-start optimization (all of them)",
    )
    parser.add_argument(
        "--profiles",
        action="store_true",
        help="time the profiles of every parameter",
    )
    args = parser.parse_args()

    warnings.simplefilter("ignore")
    logging.disable(logging.WARNING)
    import amici
    import roadrunner
    import sbmlsim_core

    results = {
        "problem": os.path.basename(args.yaml),
        "machine": {
            "cpu": cpu_name(),
            "cpus": os.cpu_count(),
            "python": platform.python_version(),
        },
        "versions": {
            "pypesto": pypesto.__version__,
            "amici": amici.__version__,
            "roadrunner": roadrunner.__version__,
            "sbmlsim_core": sbmlsim_core.__version__,
        },
        "tolerances": {"relative": RTOL, "absolute": ATOL},
        "evaluations": evaluations(args.yaml, args.repeats),
        "multistart": []
        if args.evaluations_only
        else multistart(args.yaml, args.n_starts, args.seed, args.optimizers),
        "sampling": sampling(args.yaml, args.n_samples, args.seed)
        if args.sampling
        else [],
        "profiles": profiles(args.yaml) if args.profiles else [],
    }
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
