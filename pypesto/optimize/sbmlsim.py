"""The optimizers of sbmlsim-core."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from ..history import HistoryOptions
from ..problem import Problem
from ..result import OptimizerResult
from .optimizer import Optimizer, minimize_decorator_collection
from .options import OptimizeOptions

if TYPE_CHECKING:
    from ..objective.sbmlsim import SbmlsimObjective

#: The statuses of the optimizer of sbmlsim-core by the exit flag of
#: :func:`scipy.optimize.least_squares` they are: converged (``> 0``) at the
#: gradient, the cost, the step, or the cost and the step.
EXITFLAGS = {
    "SolverConverged": 1,
    "RelativeCostTolerance": 2,
    "RelativeParamTolerance": 3,
    "RelativeCostAndParamTolerance": 4,
    "PopulationConverged": 1,
    "MaxIter": 0,
    "MaxEvaluations": 0,
    "MaxTime": 0,
    "UserRequested": 0,
}

#: The floor of the tolerances of the optimizer, the ``ftol``, ``xtol`` and
#: ``gtol`` of :func:`scipy.optimize.least_squares`.
TOLERANCE_FLOOR = 1e-8


class SbmlsimOptimizer(Optimizer):
    """The least squares optimizers of sbmlsim-core.

    The local least squares optimizers of sbmlsim-core in Rust, for a
    problem whose objective is a
    :class:`pypesto.objective.sbmlsim.SbmlsimObjective`: the residuals,
    their Jacobian and the steps of the optimizer all run in sbmlsim-core,
    without Python and the GIL in between. The methods are

    * ``'trust_region'`` (default): the trust region reflective of
      :func:`scipy.optimize.least_squares` (``method='trf'``, its subproblem
      solved exactly),
    * ``'levenberg_marquardt'``: the Levenberg-Marquardt for a box of the
      crate `basin <https://crates.io/crates/basin>`_, which reads
      ``max_iterations``, ``max_seconds`` and the tolerances of the options
      only.

    :class:`SbmlsimDifferentialEvolutionOptimizer` is the global optimizer
    of sbmlsim-core. See `the optimizer
    <https://matthiaskoenig.github.io/sbmlsim-core/fitting/#the-optimizer>`_
    in the documentation of sbmlsim-core for the methods and all their
    settings.

    Each start runs in one call of sbmlsim-core, on the threads of the
    objective, which run the simulations of an evaluation in parallel. The
    :class:`pypesto.engine.MultiProcessEngine` runs the starts of a
    multi-start optimization in parallel; give the objective ``threads=1``
    then if there are at least as many starts as CPUs.

    The optimizer searches the parameters on the scales of sbmlsim-core
    (``fit_problem.scales``) within the bounds of the parameter table of the
    PEtab problem, and minimizes the negative log-likelihood of the
    objective. Problems which pyPESTO adds terms to (the priors of
    :meth:`pypesto.petab.PetabImporter.create_problem`) are refused, as are
    parameters which pyPESTO fixes while the PEtab problem estimates them:
    keep the priors in the problem of sbmlsim-core
    (:func:`pypesto.objective.sbmlsim.petab_files` with ``priors=True``) and
    fix parameters in the parameter table instead. The history of a start
    has the function value and the gradient of its optimum only.

    Parameters
    ----------
    method:
        The optimizer, ``'trust_region'`` or ``'levenberg_marquardt'``.
    options:
        The settings of the optimizer of sbmlsim-core, the ``optimizer`` of
        a request of its contract ``fit/1`` without its ``algorithm``:

        * ``max_iterations``: the iterations (default 1000),
        * ``max_seconds``: a budget of the run, which ends at the best point
          it reached,
        * ``gradient_tolerance``, ``step_tolerance``, ``cost_tolerance``:
          scipy's ``gtol``, ``xtol`` and ``ftol``,
        * ``max_evaluations``: scipy's ``max_nfev`` (100 per parameter by
          default),
        * ``loss`` and ``f_scale``: the robust loss of the trust region,
        * ``x_scale``: the scale of the parameters, a number, one per
          parameter, or ``'jac'``,
        * ``diff_step``: the relative step of a difference quotient.

        A tolerance which is not given is the relative tolerance of the
        integrator of the objective, at least ``1e-8``.
    """

    #: The methods of the optimizer, algorithms of sbmlsim-core.
    METHODS = ("trust_region", "levenberg_marquardt")

    def __init__(
        self,
        method: str = "trust_region",
        options: dict[str, Any] | None = None,
    ):
        super().__init__()
        if method not in self.METHODS:
            raise ValueError(
                f"Unknown method {method!r} of the "
                f"{type(self).__name__}, expected one of {self.METHODS}."
            )
        if "algorithm" in (options or {}):
            raise ValueError(
                "The algorithm of sbmlsim-core is the method of the "
                "optimizer, not one of its options."
            )
        self.method = method
        self.options = dict(options or {})
        #: The runs of sbmlsim-core of the starts being minimized, by id.
        self._runs: dict[str, dict[str, Any]] = {}

    def __repr__(self) -> str:
        rep = f"<{self.__class__.__name__} method={self.method}"
        if self.options:
            rep += f" options={self.options}"
        return rep + ">"

    def is_least_squares(self) -> bool:
        """Check whether optimizer is a least squares optimizer."""
        return True

    def get_default_options(self) -> dict[str, Any]:
        """Get the default options, which do not depend on the objective."""
        return {"max_iterations": 1000}

    def supports_maxtime(self) -> bool:
        """Check whether optimizer supports time limits."""
        return True

    def set_maxtime(self, seconds: float) -> None:
        """Set the maximum wall time of a start in seconds."""
        self.options["max_seconds"] = float(seconds)

    def supports_maxiter(self) -> bool:
        """Check whether optimizer supports iteration limits."""
        return True

    def set_maxiter(self, iterations: int) -> None:
        """Set the maximum number of iterations of a start."""
        self.options["max_iterations"] = int(iterations)

    def supports_maxeval(self) -> bool:
        """Check whether optimizer supports evaluation limits."""
        return True

    def set_maxeval(self, evaluations: int) -> None:
        """Set the maximum number of evaluations of the residuals."""
        self.options["max_evaluations"] = int(evaluations)

    def settings(
        self, objective: SbmlsimObjective, start: int = 0
    ) -> dict[str, Any]:
        """Get the settings of the optimizer of sbmlsim-core for an objective.

        Parameters
        ----------
        objective:
            The objective of the problem.
        start:
            The index of the start in a multi-start optimization.
        """
        tolerance = max(objective.relative_tolerance or 0.0, TOLERANCE_FLOOR)
        settings = {
            **self.get_default_options(),
            "gradient_tolerance": tolerance,
            "step_tolerance": tolerance,
            "cost_tolerance": tolerance,
        }
        settings.update(self.options)
        settings["algorithm"] = self.method
        return settings

    def _run(
        self, problem: Problem, x0: np.ndarray, id: str | None
    ) -> dict[str, Any]:
        """Run the optimizer of sbmlsim-core from a start point.

        Returns the run of sbmlsim-core: the optimum ``x`` in its search
        space, its ``cost``, the ``start_cost``, the ``status``, the counts
        and the ``seconds``, or the ``error`` of a run which failed.
        """
        objective = sbmlsim_objective(problem)
        point = objective.to_search(problem.get_full_vector(np.asarray(x0)))
        start = int(id) if id is not None and id.isdigit() else 0
        return objective.fit_problem.optimize(
            [point[0]], self.settings(objective, start)
        )[0]

    def minimize(
        self,
        problem: Problem,
        x0: np.ndarray | None = None,
        id: str | None = None,
        history_options: HistoryOptions = None,
        optimize_options: OptimizeOptions = None,
    ) -> OptimizerResult:
        """Minimize the objective from a start point.

        See :meth:`pypesto.optimize.Optimizer.minimize`.
        """
        run = self._runs[id] = self._run(problem, x0, id)
        try:
            result = self._minimize(
                problem=problem,
                x0=x0,
                id=id,
                history_options=history_options,
                optimize_options=optimize_options,
            )
        finally:
            del self._runs[id]
        if "error" in run:
            return result
        # the evaluations of the residuals and their Jacobian by the
        # optimizer in sbmlsim-core; the function value and the gradient at
        # the optimum are the ones the history recorded
        offset = sbmlsim_objective(problem).cost_offset
        if self.check_x0_support(x0):
            result.fval0 = run["start_cost"] - offset
        result.n_res = run["evaluations"]
        result.n_sres = run["jacobians"]
        result.time += run["seconds"]
        return result

    @minimize_decorator_collection
    def _minimize(
        self,
        problem: Problem,
        x0: np.ndarray | None = None,
        id: str | None = None,
        history_options: HistoryOptions = None,
        optimize_options: OptimizeOptions = None,
    ) -> OptimizerResult:
        """Get the result of the run of a start, through the decorators."""
        run = self._runs[id]
        if "error" in run:
            raise RuntimeError(run["error"])
        objective = sbmlsim_objective(problem)
        x_full = objective.from_search(
            run["x"], problem.get_full_vector(np.asarray(x0))
        )
        x = problem.get_reduced_vector(x_full)
        # the function value and the gradient of the optimum, as pyPESTO
        # computes them (which the history records)
        fval, grad = problem.objective(x, sensi_orders=(0, 1))
        if not np.isfinite(fval):
            # sbmlsim-core penalizes a failed simulation with a constant
            # cost, whose optimizer stops where it started
            raise RuntimeError(
                f"The simulation of the optimum failed ({run['status']} "
                f"after {run['iterations']} iterations)."
            )
        message = run["status"]
        if run.get("polish_status"):
            message += f" (polish: {run['polish_status']})"
        return OptimizerResult(
            x=x,
            fval=fval,
            grad=grad,
            exitflag=EXITFLAGS.get(run["status"], -1),
            message=message,
            optimizer=str(self),
        )


class SbmlsimDifferentialEvolutionOptimizer(SbmlsimOptimizer):
    """The differential evolution of sbmlsim-core.

    The differential evolution of
    :func:`scipy.optimize.differential_evolution` (``best1bin``,
    ``updating='deferred'``) in Rust, a global search which needs no
    derivatives: every generation of its population is one batch of
    simulations of sbmlsim-core, in parallel on the threads of the
    objective. The best member is polished with the trust region of
    :class:`SbmlsimOptimizer` by default. The population is drawn in the
    bounds of the problem, so the start points are not used; the start
    ``k`` of a multi-start optimization draws from a seed derived from
    ``seed`` and ``k``, so every start searches with another population.

    See `the optimizer
    <https://matthiaskoenig.github.io/sbmlsim-core/fitting/#the-optimizer>`_
    in the documentation of sbmlsim-core for all settings.

    Parameters
    ----------
    options:
        The settings of the evolution, scipy's defaults where not given:

        * ``seed``: the seed of the draws (default 0),
        * ``population``: the members (``max(5, 15 * parameters)``),
        * ``f``: a fixed factor of the mutation, or ``dither``: the range
          of the factor drawn per generation (``[0.5, 1]``),
        * ``cr``: the crossover (0.7),
        * ``tol`` and ``atol``: the population converges where the
          standard deviation of its costs is within ``atol + tol * |mean|``
          (0.01 and 0),
        * ``polish``: polish the best member with the trust region
          (default true),

        and the settings of :class:`SbmlsimOptimizer`, of which
        ``max_iterations`` limits the generations (default 1000) and the
        others the polish.
    """

    #: The settings of the evolution itself, the others are the ones of the
    #: optimizer of sbmlsim-core.
    EVOLUTION = (
        "seed",
        "population",
        "f",
        "dither",
        "cr",
        "tol",
        "atol",
        "polish",
    )

    def __init__(self, options: dict[str, Any] | None = None):
        super().__init__(options=options)
        self.method = "differential_evolution"

    def __repr__(self) -> str:
        rep = f"<{self.__class__.__name__}"
        if self.options:
            rep += f" options={self.options}"
        return rep + ">"

    def check_x0_support(self, x_guesses: np.ndarray = None) -> bool:
        """Check whether optimizer supports/needs x0."""
        return False

    def settings(
        self, objective: SbmlsimObjective, start: int = 0
    ) -> dict[str, Any]:
        """Get the settings of the optimizer of sbmlsim-core for an objective.

        Parameters
        ----------
        objective:
            The objective of the problem.
        start:
            The index of the start, which the seed of the evolution of this
            start is derived from.
        """
        settings = super().settings(objective, start)
        evolution = {
            key: settings.pop(key) for key in self.EVOLUTION if key in settings
        }
        seed = np.random.SeedSequence([evolution.get("seed", 0), start])
        evolution["seed"] = int(seed.generate_state(1, np.uint64)[0])
        settings["algorithm"] = {"differential_evolution": evolution}
        return settings


def sbmlsim_objective(problem: Problem) -> SbmlsimObjective:
    """Get the SbmlsimObjective of a problem which the optimizer can run.

    Parameters
    ----------
    problem:
        The problem.

    Raises
    ------
    ValueError:
        If the objective of the problem is no SbmlsimObjective, or pyPESTO
        fixes a parameter which the PEtab problem estimates.
    """
    from ..objective.sbmlsim import SbmlsimObjective

    objective = problem.objective
    if not isinstance(objective, SbmlsimObjective):
        raise ValueError(
            "The SbmlsimOptimizer optimizes problems whose objective is an "
            f"SbmlsimObjective, not a {type(objective).__name__}: keep the "
            "priors in the PEtab problem of sbmlsim-core "
            "(`petab_files(..., priors=True)`)."
        )
    fixed = set(problem.x_fixed_indices) & set(objective.estimated_indices)
    if fixed:
        raise ValueError(
            "The SbmlsimOptimizer cannot fix parameters which the PEtab "
            "problem estimates, fix them in its parameter table instead: "
            f"{sorted(problem.x_names[i] for i in fixed)}."
        )
    return objective
