"""Benchmark of sbmlsim-core, AMICI and RoadRunner in pyPESTO.

Runs the objective evaluations and a multi-start optimization of a PEtab
problem with each simulator and writes the results as JSON::

    python benchmark.py <problem.yaml> <results.json> [--n-starts 100]
        [--evaluations-only]

All simulators integrate with the same tolerances. The multi-start
optimizations start from the same points.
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


def multistart(yaml: str, n_starts: int, seed: int) -> list[dict]:
    """Run a multi-start optimization with every simulator and engine."""
    n_cpus = os.cpu_count()
    setups = [
        ("amici", {}, pypesto.engine.SingleCoreEngine()),
        ("amici", {}, pypesto.engine.MultiProcessEngine(n_procs=n_cpus)),
        ("roadrunner", {}, pypesto.engine.SingleCoreEngine()),
        ("sbmlsim", {}, pypesto.engine.SingleCoreEngine()),
        # one pool of all CPUs per process: the CPUs are oversubscribed
        ("sbmlsim", {}, pypesto.engine.MultiProcessEngine(n_procs=n_cpus)),
        ("sbmlsim", {}, pypesto.engine.SbmlsimEngine()),
    ]
    x_guesses = None
    rows = []
    for simulator, kwargs, engine in setups:
        problem, _ = create_problem(yaml, simulator, **kwargs)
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
        optimizer = optimize.FidesOptimizer(
            options={"maxiter": 1000}, verbose=logging.ERROR
        )
        start = time.perf_counter()
        result = optimize.minimize(
            problem=problem,
            optimizer=optimizer,
            n_starts=n_starts,
            engine=engine,
            progress_bar=False,
        )
        wall = time.perf_counter() - start
        fvals = np.array(result.optimize_result.fval, dtype=float)
        best = float(np.nanmin(fvals))
        processes, threads = 1, 1
        if isinstance(engine, pypesto.engine.MultiProcessEngine):
            processes = min(engine.n_procs, n_starts)
        if simulator == "sbmlsim":
            objective = simulator_objective(problem)
            threads = objective.fit_problem.threads
            if isinstance(engine, pypesto.engine.SbmlsimEngine):
                processes, threads = engine.split(objective, n_starts)
        row = {
            "simulator": simulator,
            "engine": type(engine).__name__,
            "processes": processes,
            "threads": threads,
            "wall_s": wall,
            "best_fval": best,
            "converged": int(np.sum(fvals < best + 0.1)),
            "n_fval": int(np.sum(result.optimize_result.n_fval)),
            "n_grad": int(np.sum(result.optimize_result.n_grad)),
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
        else multistart(args.yaml, args.n_starts, args.seed),
    }
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
