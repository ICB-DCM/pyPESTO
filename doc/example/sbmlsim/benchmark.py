"""Benchmark of sbmlsim-core, AMICI and RoadRunner in pyPESTO.

Runs the objective evaluations, a multi-start optimization, the sampling,
a hierarchical multi-start optimization and the profiles of a PEtab
problem with each simulator, optimizer and engine and writes the results
as JSON::

    python benchmark.py <problem.yaml> <results.json> [--n-starts 100]
        [--evaluations-only] [--sampling] [--hierarchical {boehm,scalings}]
        [--profiles] [--max-load 2]

All simulators integrate with the same tolerances. The multi-start
optimizations start from the same points, the samplers from the same
point with the same seed, and the profiles from the same optimum.
``--max-load`` waits before every timed run until the 1-minute load
average of the machine is below it; the load averages before and after
every section are part of the results.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import platform
import re
import sys
import time
import warnings
from pathlib import Path

import fides
import numpy as np

import pypesto
import pypesto.engine
import pypesto.optimize as optimize
import pypesto.petab
import pypesto.profile as profile
import pypesto.sample as sample
from pypesto.C import INNER_PARAMETERS, PARAMETER_TYPE
from pypesto.result import McmcPtResult

RTOL = 1e-8
ATOL = 1e-12


def model_name(yaml: str) -> str:
    """Get the name of the AMICI model of a problem, by its directories."""
    return re.sub(r"\W", "_", "_".join(Path(yaml).resolve().parts[-3:-1]))


def create_problem(
    yaml: str, simulator: str, **kwargs
) -> tuple[pypesto.Problem, np.ndarray]:
    """Create the pyPESTO problem of a simulator, at the tolerances.

    Returns the problem and its nominal parameters.
    """
    importer = pypesto.petab.PetabImporter.from_yaml(
        yaml, simulator_type=simulator, model_name=model_name(yaml)
    )
    problem = import_problem(importer, simulator, **kwargs)
    nominal = np.asarray(importer.petab_problem.x_nominal_scaled)
    return problem, problem.get_reduced_vector(nominal)


def import_problem(
    importer: pypesto.petab.PetabImporter, simulator: str, **kwargs
) -> pypesto.Problem:
    """Create the pyPESTO problem of an importer, at the tolerances."""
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
    return problem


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


def evaluations(
    yaml: str, repeats: int, max_load: float | None = None
) -> list[dict]:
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
            wait_until_quiet(max_load)
            row["fun_ms"] = time_call(objective, x, (0,), repeats)
            row["fun_grad_ms"] = time_call(objective, x, (0, 1), repeats)
        except Exception as e:  # a simulator which fails on the problem
            row["error"] = f"{type(e).__name__}: {e}"[:200]
        report(row)
        rows.append(row)
    return rows


def multistart(
    yaml: str,
    n_starts: int,
    seed: int,
    optimizers: list[str] | None = None,
    max_load: float | None = None,
) -> list[dict]:
    """Run a multi-start optimization with every simulator and engine.

    ``optimizers`` restricts the runs to the optimizers of these names.
    """
    n_cpus = os.cpu_count()
    fides = "fides"
    trf = "scipy_ls_trf"
    rust = "sbmlsim"
    single = pypesto.engine.SingleCoreEngine()
    processes = pypesto.engine.MultiProcessEngine(n_procs=n_cpus)
    # sbmlsim-core on a single core runs the simulations of an evaluation on
    # all CPUs, in one process per CPU on one thread each
    setups = [
        ("amici", fides, processes, None),
        ("sbmlsim", fides, single, None),
        ("sbmlsim", fides, processes, 1),
        # the trust region of scipy in python and of sbmlsim-core in Rust
        ("amici", trf, processes, None),
        ("sbmlsim", trf, processes, 1),
        ("sbmlsim", rust, single, None),
        ("sbmlsim", rust, processes, 1),
    ]
    if optimizers is not None:
        setups = [setup for setup in setups if setup[1] in optimizers]
    x_guesses = None
    rows = []
    for simulator, optimizer_name, engine, threads in setups:
        kwargs = {} if threads is None else {"threads": threads}
        try:
            problem, _ = create_problem(yaml, simulator, **kwargs)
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
            optimizer = optimize.SbmlsimOptimizer(
                options={"max_iterations": 1000}
            )
        wait_until_quiet(max_load)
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
        n_procs, threads = 1, 1
        if isinstance(engine, pypesto.engine.MultiProcessEngine):
            n_procs = min(engine.n_procs, n_starts)
        if simulator == "sbmlsim":
            threads = simulator_objective(problem).fit_problem.threads
        row = {
            "simulator": simulator,
            "optimizer": optimizer_name,
            "engine": type(engine).__name__,
            "processes": n_procs,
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


def effective_sample_size(chains: np.ndarray) -> tuple[int, float, float]:
    """Get the burn-in and the effective sample sizes of Markov chains.

    The Geweke test of pyPESTO gives the burn-in of every chain and the
    effective sample size of pyPESTO the one of the rest of it, none for a
    chain which does not converge in its samples. As the Geweke test
    rejects whole chains of hard problems, the effective sample size after a
    burn-in of the first half of every chain is given as well. The effective
    sample size of the chains is the sum of theirs, and their burn-in the
    median of the ones of the Geweke test.
    """
    burn_ins, sizes, half_sizes = [], [], []
    for chain in chains:
        trace = np.zeros((1, len(chain)))
        for half in (False, True):
            result = pypesto.Result()
            result.sample_result = McmcPtResult(
                trace_x=chain[np.newaxis],
                trace_neglogpost=trace,
                trace_neglogprior=trace,
                betas=[1.0],
            )
            if half:
                result.sample_result.burn_in = len(chain) // 2
                half_sizes.append(sample.effective_sample_size(result) or 0.0)
            else:
                burn_ins.append(sample.geweke_test(result))
                sizes.append(sample.effective_sample_size(result) or 0.0)
    return (
        int(np.median(burn_ins)),
        float(np.sum(sizes)),
        float(np.sum(half_sizes)),
    )


def sampling(
    yaml: str,
    n_samples: int,
    seed: int,
    n_chains: int | None = None,
    max_load: float | None = None,
) -> list[dict]:
    """Sample the posterior with every simulator, one by one or as batches.

    Parallel tempering of adaptive Metropolis chains and the ensemble of
    emcee, from the nominal point. With sbmlsim-core, the samplers evaluate
    the proposals of all chains (the walkers of emcee) as one batch, on the
    threads of sbmlsim-core; one by one is the call per proposal of any
    objective. The effective sample size is the one of the chain at
    temperature 1 of parallel tempering and the sum of the ones of the
    walkers of emcee (see :func:`effective_sample_size`). ``n_chains`` is the
    number of chains of parallel tempering and of walkers of emcee, twice the
    number of CPUs by default.
    """
    n_cpus = os.cpu_count()
    if n_chains is None:
        n_chains = 2 * n_cpus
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
                sampler = sample.ParallelTemperingSampler(
                    internal_sampler=sample.AdaptiveMetropolisSampler(),
                    n_chains=n_chains,
                    options={"show_progress": False},
                )
                sampler.initialize(problem, x)
                if not batch:
                    sampler._evaluates_together = lambda: False
                n_evaluations = n_samples * n_chains
                wait_until_quiet(max_load)
                start = time.perf_counter()
                sampler.sample(n_samples)
                wall = time.perf_counter() - start
                chains = sampler.get_samples().trace_x[:1]
            else:
                n_walkers = n_chains
                sampler = sample.EmceeSampler(
                    nwalkers=n_walkers,
                    sampler_args={} if batch else {"vectorize": False},
                    run_args={"progress": False},
                )
                sampler.initialize(problem, x)
                n_evaluations = n_samples * n_walkers
                wait_until_quiet(max_load)
                start = time.perf_counter()
                sampler.sample(n_samples)
                wall = time.perf_counter() - start
                chains = sampler.sampler.get_chain().swapaxes(0, 1)
            burn_in, ess, ess_half = effective_sample_size(chains)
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
                "burn_in": burn_in,
                "effective_sample_size": ess,
                "effective_samples_per_s": ess / wall,
                "effective_sample_size_half": ess_half,
                "effective_samples_half_per_s": ess_half / wall,
                "best_neglogpost": float(np.nanmin(trace)),
            }
            report(row)
            rows.append(row)
    return rows


def hierarchical_petab_problem(yaml: str, inner: str):
    """Get the PEtab problem of a hierarchical optimization.

    ``boehm`` is the problem of Boehm with relative data of pyPESTO's
    examples, its offsets, scalings and noise sigmas marked as inner
    parameters, ``scalings`` the problem of ``yaml`` with its parameters
    ``scaling_*`` marked as scalings.
    """
    if inner == "boehm":
        from pypesto.testing.examples import (
            get_Boehm_JProteomeRes2014_hierarchical_petab_corrected_bounds,
        )

        return get_Boehm_JProteomeRes2014_hierarchical_petab_corrected_bounds()
    petab_problem = pypesto.petab.PetabImporter.from_yaml(yaml).petab_problem
    parameter_df = petab_problem.parameter_df
    parameter_df[PARAMETER_TYPE] = [
        "scaling" if x_id.startswith("scaling_") else None
        for x_id in parameter_df.index
    ]
    return petab_problem


def hierarchical(
    yaml: str,
    inner: str,
    n_starts: int,
    seed: int,
    max_load: float | None = None,
) -> list[dict]:
    """Run a hierarchical and a full multi-start optimization.

    sbmlsim-core and AMICI optimize the outer parameters of the
    hierarchical problem, with the inner parameters at their optimum, and
    all parameters of the full problem, from the same starts: the outer
    parameters uniform in their bounds, the inner ones of the full problem
    at their optimum of the start. ``converged`` counts the starts within
    ``0.1`` of the best objective function value of all runs.
    """
    n_cpus = os.cpu_count()
    engine = pypesto.engine.MultiProcessEngine(n_procs=n_cpus)
    petab_problem = hierarchical_petab_problem(yaml, inner)

    def create(simulator: str, is_hierarchical: bool) -> pypesto.Problem:
        importer = pypesto.petab.PetabImporter(
            copy.deepcopy(petab_problem),
            simulator_type=simulator,
            model_name=f"{model_name(yaml)}_hierarchical",
            hierarchical=is_hierarchical,
        )
        kwargs = {"threads": 1} if simulator == "sbmlsim" else {}
        return import_problem(importer, simulator, **kwargs)

    problems = {
        (simulator, is_hierarchical): create(simulator, is_hierarchical)
        for simulator in ("sbmlsim", "amici")
        for is_hierarchical in (True, False)
    }
    outer, full = problems["sbmlsim", True], problems["sbmlsim", False]
    if problems["amici", True].x_names != outer.x_names:
        raise ValueError("The outer parameters of AMICI and sbmlsim differ.")
    rng = np.random.default_rng(seed)
    starts = rng.uniform(outer.lb, outer.ub, size=(n_starts, outer.dim))
    nominal = dict(
        zip(petab_problem.x_ids, petab_problem.x_nominal_scaled, strict=True)
    )
    full_starts = []
    for x in starts:
        x_full = outer.get_full_vector(x, outer.x_fixed_vals)
        values = nominal | dict(zip(outer.x_names, x_full, strict=True))
        # on the scales of the full problem; none if the simulation fails
        inner_values = outer.objective(x, return_dict=True).get(
            INNER_PARAMETERS
        )
        if inner_values is not None:
            values |= dict(zip(outer.inner_x_names, inner_values, strict=True))
        full_starts.append([values[x_id] for x_id in full.x_names])
    for (_, is_hierarchical), problem in problems.items():
        problem.set_x_guesses(
            [problem.get_full_vector(x, problem.x_fixed_vals) for x in starts]
            if is_hierarchical
            else full_starts
        )
    # the hierarchical objective has no Fisher information matrix
    fides_bfgs = optimize.FidesOptimizer(
        options={"maxiter": 1000},
        hessian_update=fides.BFGS(),
        verbose=logging.ERROR,
    )
    fides_fim = optimize.FidesOptimizer(
        options={"maxiter": 1000}, verbose=logging.ERROR
    )
    rust = optimize.SbmlsimOptimizer()
    setups = [
        ("sbmlsim", True, "fides BFGS", fides_bfgs),
        ("sbmlsim", True, "sbmlsim", rust),
        ("amici", True, "fides BFGS", fides_bfgs),
        ("sbmlsim", False, "fides", fides_fim),
        ("sbmlsim", False, "sbmlsim", rust),
        ("amici", False, "fides", fides_fim),
    ]
    rows, fvals = [], []
    for simulator, is_hierarchical, optimizer_name, optimizer in setups:
        wait_until_quiet(max_load)
        start = time.perf_counter()
        result = optimize.minimize(
            problem=problems[simulator, is_hierarchical],
            optimizer=optimizer,
            n_starts=n_starts,
            engine=engine,
            progress_bar=False,
        )
        wall = time.perf_counter() - start
        fvals.append(np.array(result.optimize_result.fval, dtype=float))
        rows.append(
            {
                "simulator": simulator,
                "problem": "hierarchical" if is_hierarchical else "full",
                "optimizer": optimizer_name,
                "processes": min(n_cpus, n_starts),
                "threads": 1,
                "starts": n_starts,
                "wall_s": wall,
                "best_fval": float(np.nanmin(fvals[-1])),
                # the evaluations of the objective function or of the
                # residuals
                "n_fval": int(
                    np.sum(result.optimize_result.n_fval)
                    + np.sum(result.optimize_result.n_res)
                ),
                "n_grad": int(
                    np.sum(result.optimize_result.n_grad)
                    + np.sum(result.optimize_result.n_sres)
                ),
            }
        )
        report(rows[-1])
    best = min(row["best_fval"] for row in rows)
    for row, row_fvals in zip(rows, fvals, strict=True):
        row["converged"] = int(np.sum(row_fvals < best + 0.1))
    return rows


def profiles(yaml: str, max_load: float | None = None) -> list[dict]:
    """Profile every parameter with every simulator and engine.

    The profiles of a simulator start at its optimum of fides from the
    nominal point. The profile of every parameter is one task of the engine.
    """
    n_cpus = os.cpu_count()
    optimizer = optimize.FidesOptimizer(
        options={"maxiter": 1000}, verbose=logging.ERROR
    )
    engine = pypesto.engine.MultiProcessEngine(n_procs=n_cpus)
    setups = [("amici", {}), ("sbmlsim", {"threads": 1})]
    rows = []
    for simulator, kwargs in setups:
        problem, x = create_problem(yaml, simulator, **kwargs)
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
        wait_until_quiet(max_load)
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


def wait_until_quiet(max_load: float | None) -> None:
    """Wait until the 1-minute load average is below ``max_load``."""
    while max_load is not None and os.getloadavg()[0] >= max_load:
        time.sleep(10)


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
        "--n-chains",
        type=int,
        help="the chains of parallel tempering and the walkers of emcee "
        "(twice the number of CPUs)",
    )
    parser.add_argument(
        "--optimizers",
        nargs="+",
        choices=["fides", "scipy_ls_trf", "sbmlsim"],
        help="the optimizers of the multi-start optimization (all of them)",
    )
    parser.add_argument(
        "--hierarchical",
        choices=["boehm", "scalings"],
        help="time a hierarchical multi-start optimization of the relative "
        "data of Boehm or of the problem with its scalings",
    )
    parser.add_argument(
        "--profiles",
        action="store_true",
        help="time the profiles of every parameter",
    )
    parser.add_argument(
        "--max-load",
        type=float,
        help="wait before every timed run until the 1-minute load average "
        "is below this",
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
            # the load averages (1, 5 and 15 minutes) of every section
            "load": {},
        },
        "versions": {
            "pypesto": pypesto.__version__,
            "amici": amici.__version__,
            "roadrunner": roadrunner.__version__,
            "sbmlsim_core": sbmlsim_core.__version__,
        },
        "tolerances": {"relative": RTOL, "absolute": ATOL},
    }
    sections = [
        (
            "evaluations",
            True,
            lambda: evaluations(args.yaml, args.repeats, args.max_load),
        ),
        (
            "multistart",
            not args.evaluations_only,
            lambda: multistart(
                args.yaml,
                args.n_starts,
                args.seed,
                args.optimizers,
                args.max_load,
            ),
        ),
        (
            "sampling",
            args.sampling,
            lambda: sampling(
                args.yaml,
                args.n_samples,
                args.seed,
                args.n_chains,
                args.max_load,
            ),
        ),
        (
            "hierarchical",
            args.hierarchical is not None,
            lambda: hierarchical(
                args.yaml,
                args.hierarchical,
                args.n_starts,
                args.seed,
                args.max_load,
            ),
        ),
        (
            "profiles",
            args.profiles,
            lambda: profiles(args.yaml, args.max_load),
        ),
    ]
    for name, enabled, section in sections:
        results[name] = []
        if enabled:
            before = os.getloadavg()
            results[name] = section()
            results["machine"]["load"][name] = {
                "before": before,
                "after": os.getloadavg(),
            }
        # the results so far, as every section can take a while
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
