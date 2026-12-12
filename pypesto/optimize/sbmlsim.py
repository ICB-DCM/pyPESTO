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

#: The exit flags of :func:`scipy.optimize.least_squares` of a
#: convergence at the cost (``2``), the step (``3``) or both (``4``). Every
#: other convergence, a status of ``sbmlsim_core.FIT_CONVERGED``, is ``1``.
CONVERGENCE_EXITFLAGS = {
    "RelativeCostTolerance": 2,
    "CostTolerance": 2,
    "RelativeParamTolerance": 3,
    "ParamTolerance": 3,
    "RelativeCostAndParamTolerance": 4,
}

#: The statuses of a run which reached a limit of its iterations, its
#: evaluations or its time, or was stopped, the exit flag ``0``.
LIMITS = ("MaxIter", "MaxEvaluations", "MaxTime", "UserRequested")


def exitflag(status: str) -> int:
    """Get the exit flag of a status of an optimizer of sbmlsim-core.

    A convergence, a status of ``sbmlsim_core.FIT_CONVERGED``, is ``1``, or
    the exit flag of :func:`scipy.optimize.least_squares` of
    :data:`CONVERGENCE_EXITFLAGS`. A run which reached a limit
    (:data:`LIMITS`) is ``0``, any other status, a failure of the
    optimizer, ``-1``.

    Parameters
    ----------
    status:
        The status of a run of an optimizer of sbmlsim-core.
    """
    import sbmlsim_core

    if status in sbmlsim_core.FIT_CONVERGED:
        return CONVERGENCE_EXITFLAGS.get(status, 1)
    if status in LIMITS:
        return 0
    return -1


#: The floor of the tolerances of the optimizer, the ``ftol``, ``xtol`` and
#: ``gtol`` of :func:`scipy.optimize.least_squares`.
TOLERANCE_FLOOR = 1e-8

#: The documentation of the optimizers of sbmlsim-core and their settings.
DOCUMENTATION = (
    "https://matthiaskoenig.github.io/sbmlsim-core/fitting/#the-optimizer"
)


def fit_methods() -> dict[str, dict[str, Any]]:
    """Get the optimizers of sbmlsim-core, ``sbmlsim_core.FIT_METHODS``.

    By name, the ``kind`` of an optimizer (``'least_squares'``,
    ``'gradient'``, ``'derivative_free'`` or ``'global'``), the ``settings``
    it reads, its own ``options``, whether it ``uses_start`` and whether it
    needs ``finite_bounds``.
    """
    try:
        import sbmlsim_core
    except ImportError as error:
        raise ImportError(
            "The SbmlsimOptimizer requires sbmlsim-core: "
            "`pip install pypesto[sbmlsim]`."
        ) from error
    return sbmlsim_core.FIT_METHODS


class SbmlsimOptimizer(Optimizer):
    """The optimizers of sbmlsim-core.

    The optimizers of sbmlsim-core in Rust, for a problem whose objective is
    a :class:`pypesto.objective.sbmlsim.SbmlsimObjective`: the residuals,
    their Jacobian and the steps of the optimizer all run in sbmlsim-core,
    without Python and the GIL in between. The methods are

    * least squares, which take the residuals and their Jacobian:

      * ``'trust_region'`` (default): the trust region reflective of
        :func:`scipy.optimize.least_squares` (``method='trf'``, its
        subproblem solved exactly), the only one which reads ``loss`` and
        ``f_scale``,
      * ``'levenberg_marquardt'``: the Levenberg-Marquardt for a box of the
        crate `basin <https://crates.io/crates/basin>`_ (options ``tau``,
        ``rstep``, ``theta``),

    * gradient based, on the gradient ``J^T r`` of the cost of the
      residuals:

      * ``'lbfgsb'``: L-BFGS-B (``memory``),
      * ``'tnc'``: the truncated Newton method (``memory``,
        ``max_cg_iterations``, ``cg_tolerance``, ``difference_step``),
      * ``'slsqp'``: sequential least squares programming (``accuracy``,
        ``max_subproblem_iterations``),

    * derivative free:

      * ``'bobyqa'``: BOBYQA (``initial_radius``, ``final_radius``,
        ``interpolation_points``),
      * ``'cobyla'``: COBYLA (``initial_radius``, ``final_radius``),
      * ``'nelder_mead'``: the bounded Nelder-Mead (``adaptive``,
        ``simplex_size_tolerance``, ``simplex_cost_tolerance``),
      * ``'mads'``: the mesh adaptive direct search (``initial_poll_size``,
        ``minimum_poll_size``),

    * global, whose population is evaluated in one batch of simulations:

      * ``'differential_evolution'``: the differential evolution of
        :func:`scipy.optimize.differential_evolution` (``best1bin``,
        ``updating='deferred'``), with scipy's defaults of its options:
        ``seed`` (0), ``population``, the members
        (``max(5, 15 * parameters)``), ``f``, a fixed factor of the
        mutation, or ``dither``, the range of the factor drawn per
        generation (``[0.5, 1]``), ``cr``, the crossover (0.7), ``tol`` and
        ``atol``: the population converges where the standard deviation of
        its costs is within ``atol + tol * |mean|`` (0.01 and 0), and
        ``polish``: polish the best member with the trust region (true).
        ``max_iterations`` limits its generations, the other settings the
        polish,
      * ``'cma_es'``: CMA-ES for a box from the start point (``seed``,
        ``sigma``, ``population``, ``distribution_tolerance``),
      * ``'particle_swarm'``: a particle swarm in the bounds (``seed``,
        ``swarm_size``, ``inertia``, ``cognitive``, ``social``),
      * ``'direct'``: DIRECT, a deterministic search of the bounds
        (``epsilon``, ``radius_tolerance``, ``volume_tolerance``),
      * ``'gbnm'``: the globalized bounded Nelder-Mead (``seed``,
        ``restart_candidates``, ``initial_simplex_fraction``).

    The optimizers besides the trust region and the differential evolution
    are the ones of basin.
    See `the optimizer
    <https://matthiaskoenig.github.io/sbmlsim-core/fitting/#the-optimizer>`_
    in the documentation of sbmlsim-core for what every method does, which
    settings it reads and the defaults of its options;
    ``sbmlsim_core.FIT_METHODS`` lists them. ``differential_evolution``,
    ``particle_swarm``, ``direct`` and ``gbnm`` search the box of the bounds
    and need finite bounds; ``differential_evolution``, ``particle_swarm``
    and ``direct`` do not use the start point. A seeded method draws from a
    seed derived from ``seed`` and the index of the start, so every start of
    a multi-start optimization searches with other draws.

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

    The problem of a hierarchical objective
    (:class:`pypesto.problem.HierarchicalProblem`, from
    :class:`pypesto.petab.PetabImporter` with ``hierarchical=True``) is
    optimized in its outer parameters, with the inner parameters solved in
    closed form at every evaluation; the result of a start holds the inner
    parameters at its optimum (``inner_parameters``).

    Parameters
    ----------
    method:
        The optimizer, one of ``sbmlsim_core.FIT_METHODS``.
    options:
        The settings of the method, the settings of the ``optimizer`` of a
        request of the contract ``fit/1`` of sbmlsim-core and the options of
        the method in one dictionary. The settings every method reads:

        * ``max_iterations``: the iterations or generations (default 1000),
        * ``max_seconds``: a budget of the run, which ends at the best point
          it reached,

        and the ones some read:

        * ``max_evaluations``: the evaluations of the cost (scipy's
          ``max_nfev`` of the trust region, 100 per parameter by default),
        * ``gradient_tolerance``, ``step_tolerance``, ``cost_tolerance``:
          scipy's ``gtol``, ``xtol`` and ``ftol``,
        * ``loss`` and ``f_scale``: the robust loss of the trust region,
        * ``hessian``: the model of the Hessian of the trust region and of
          the polish of an evolution, ``'gauss_newton'`` (``J^T J``, the
          default) or ``'bfgs'``, a BFGS approximation from the gradients
          ``J^T r`` (the default of a hierarchical problem, whose profiled
          residuals have a Gauss-Newton matrix far from the Hessian),
        * ``x_scale``: the scale of the parameters, a number, one per
          parameter, or ``'jac'``,
        * ``diff_step``: the relative step of a difference quotient, and
          ``automatic_diff_step``: a base step of the forward differences,
          scaled by ``max(1, abs(x))``.

        A tolerance the method reads which is not given is the relative
        tolerance of the integrator of the objective, at least ``1e-8``. A
        setting or an option the method does not read is refused.
    """

    def __init__(
        self,
        method: str = "trust_region",
        options: dict[str, Any] | None = None,
    ):
        super().__init__()
        methods = fit_methods()
        if method not in methods:
            raise ValueError(
                f"Unknown method {method!r} of the {type(self).__name__}, "
                f"expected one of {sorted(methods)}; see {DOCUMENTATION}."
            )
        options = dict(options or {})
        if "algorithm" in options:
            raise ValueError(
                "The algorithm of sbmlsim-core is the method of the "
                "optimizer, not one of its options."
            )
        self.method = method
        #: What sbmlsim-core says of the method, its entry of
        #: ``sbmlsim_core.FIT_METHODS``.
        self.fit_method = methods[method]
        known = (*self.fit_method["settings"], *self.fit_method["options"])
        unknown = sorted(set(options) - set(known))
        if unknown:
            raise ValueError(
                f"The method {method!r} of the {type(self).__name__} does "
                f"not read the options {unknown}; it reads {list(known)}. "
                f"See {DOCUMENTATION}."
            )
        self.options = options
        #: The runs of sbmlsim-core of the starts being minimized, by id.
        self._runs: dict[str, dict[str, Any]] = {}

    def __repr__(self) -> str:
        rep = f"<{self.__class__.__name__} method={self.method}"
        if self.options:
            rep += f" options={self.options}"
        return rep + ">"

    def is_least_squares(self) -> bool:
        """Check whether optimizer is a least squares optimizer."""
        return self.fit_method["kind"] == "least_squares"

    def check_x0_support(self, x_guesses: np.ndarray = None) -> bool:
        """Check whether optimizer supports/needs x0."""
        return self.fit_method["uses_start"]

    def get_default_options(self) -> dict[str, Any]:
        """Get the default options, which do not depend on the objective."""
        return {"max_iterations": 1000}

    def supports_maxtime(self) -> bool:
        """Check whether optimizer supports time limits."""
        return "max_seconds" in self.fit_method["settings"]

    def set_maxtime(self, seconds: float) -> None:
        """Set the maximum wall time of a start in seconds."""
        self.options["max_seconds"] = float(seconds)

    def supports_maxiter(self) -> bool:
        """Check whether optimizer supports iteration limits."""
        return "max_iterations" in self.fit_method["settings"]

    def set_maxiter(self, iterations: int) -> None:
        """Set the maximum number of iterations of a start."""
        self.options["max_iterations"] = int(iterations)

    def supports_maxeval(self) -> bool:
        """Check whether optimizer supports evaluation limits."""
        return "max_evaluations" in self.fit_method["settings"]

    def set_maxeval(self, evaluations: int) -> None:
        """Set the maximum number of evaluations of the residuals."""
        if not self.supports_maxeval():
            raise ValueError(
                f"The method {self.method!r} has no limit of the evaluations."
            )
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
            The index of the start in a multi-start optimization, which the
            seed of a seeded method is derived from.
        """
        reads = self.fit_method["settings"]
        tolerance = max(objective.relative_tolerance or 0.0, TOLERANCE_FLOOR)
        settings = {**self.get_default_options()}
        settings.update(
            {
                field: tolerance
                for field in reads
                if field.endswith("_tolerance")
            }
        )
        settings.update(
            {key: value for key, value in self.options.items() if key in reads}
        )
        options = {
            key: value
            for key, value in self.options.items()
            if key in self.fit_method["options"]
        }
        if "seed" in self.fit_method["options"]:
            seed = np.random.SeedSequence([options.get("seed", 0), start])
            options["seed"] = int(seed.generate_state(1, np.uint64)[0])
        settings["algorithm"] = (
            {self.method: options} if options else self.method
        )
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
            exitflag=exitflag(run["status"]),
            message=message,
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
