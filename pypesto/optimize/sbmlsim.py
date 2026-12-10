"""The optimizer of sbmlsim-core, which runs the starts in Rust."""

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
    """The trust region optimizer of sbmlsim-core.

    The least squares optimizer of sbmlsim-core (the reflective trust region
    of :func:`scipy.optimize.least_squares`, ``method='trf'``, in Rust) for a
    problem whose objective is a
    :class:`pypesto.objective.sbmlsim.SbmlsimObjective`: the residuals, their
    Jacobian and the steps of the optimizer all run in sbmlsim-core, without
    Python and the GIL in between.

    With :class:`pypesto.engine.SbmlsimEngine`, the starts of a multi-start
    optimization run in one call of sbmlsim-core, next to each other on its
    thread pool, which they share with the simulations of their evaluations:
    no processes to start, no problem to compile again, and no thread left
    idle while a start waits for the simulations of another one. Any other
    engine runs the starts one by one, each in one call.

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
    options:
        The settings of the optimizer of sbmlsim-core (the ``optimizer`` of
        a request of its contract ``fit/1``), e.g. ``max_iterations``,
        ``gradient_tolerance``, ``step_tolerance`` and ``cost_tolerance``.
        A tolerance which is not given is the relative tolerance of the
        integrator of the objective, at least ``1e-8``; the iterations are
        at most 1000 by default.
    """

    def __init__(self, options: dict[str, Any] | None = None):
        super().__init__()
        self.options = dict(options or {})
        #: The runs of starts which the engine ran together, by their id.
        self._runs: dict[str, dict[str, Any]] = {}

    def __repr__(self) -> str:
        rep = f"<{self.__class__.__name__}"
        if self.options:
            rep += f" options={self.options}"
        return rep + ">"

    def is_least_squares(self) -> bool:
        """Check whether optimizer is a least squares optimizer."""
        return True

    def settings(self, objective: SbmlsimObjective) -> dict[str, Any]:
        """Get the settings of the optimizer of sbmlsim-core for an objective.

        Parameters
        ----------
        objective:
            The objective of the problem.
        """
        tolerance = max(objective.relative_tolerance or 0.0, TOLERANCE_FLOOR)
        settings = {
            "max_iterations": 1000,
            "gradient_tolerance": tolerance,
            "step_tolerance": tolerance,
            "cost_tolerance": tolerance,
        }
        settings.update(self.options)
        return settings

    def run(
        self,
        problem: Problem,
        starts: list[np.ndarray],
        fit_problem: Any = None,
    ) -> list[dict[str, Any]]:
        """Run the optimizer of sbmlsim-core from starts, next to each other.

        Parameters
        ----------
        problem:
            The problem, whose objective is an SbmlsimObjective.
        starts:
            The start points, free parameter vectors of ``problem``.
        fit_problem:
            The problem of sbmlsim-core to run them on, whose thread pool
            they share. Defaults to the one of the objective.

        Returns
        -------
        The runs of sbmlsim-core, one per start: the optimum ``x`` in the
        search space of sbmlsim-core, its ``cost``, the ``start_cost``, the
        ``status``, the counts and the ``seconds``, or the ``error`` of a
        run which failed.
        """
        objective = sbmlsim_objective(problem)
        points = [
            objective.to_search(problem.get_full_vector(np.asarray(x0)))[0]
            for x0 in starts
        ]
        fit_problem = fit_problem or objective.fit_problem
        return fit_problem.optimize(points, self.settings(objective))

    def minimize(
        self,
        problem: Problem,
        x0: np.ndarray | None = None,
        id: str | None = None,
        history_options: HistoryOptions = None,
        optimize_options: OptimizeOptions = None,
    ) -> OptimizerResult:
        """Minimize the objective from a start point.

        See :meth:`pypesto.optimize.Optimizer.minimize`. The start ran in
        sbmlsim-core already when the engine ran it with the other starts.
        """
        if id not in self._runs:
            sbmlsim_objective(problem)
            self._runs[id] = self.run(problem, [x0])[0]
        run = self._runs[id]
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
        return OptimizerResult(
            x=x,
            fval=fval,
            grad=grad,
            exitflag=EXITFLAGS.get(run["status"], -1),
            message=run["status"],
            optimizer=str(self),
        )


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
