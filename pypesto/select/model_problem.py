"""Calibrate a PEtab Select model with pyPESTO."""

import inspect
import time
import warnings
from collections.abc import Callable
from typing import Any, Optional

import numpy as np
import petab_select.ui
from petab_select import Criterion, Model
from petab_select.constants import PETAB_PROBLEM

from ..objective import ObjectiveBase
from ..optimize import minimize
from ..problem import Problem
from ..result import OptimizerResult, Result
from ..startpoint import NoStartpoints, to_startpoint_method
from ..util import _PYPESTO_DIR
from .misc import (
    SacessMinimizeMethod,
    correct_x_guesses,
    model_to_pypesto_problem,
)

OBJECTIVE_CUSTOMIZER_TYPE = Callable[[ObjectiveBase], None]
TYPE_POSTPROCESSOR = Callable[["ModelProblem"], None]  # noqa: F821


__all__ = ["ModelProblem"]


class ModelProblem:
    """Handles all required calibration tasks on a model.

    Handles the creation, estimation, and evaluation of a model. Here, a model
    is a PEtab problem that is patched with a dictionary of custom parameter
    values (which may specify that the parameter should be estimated).
    Evaluation refers to criterion values such as AIC.

    Attributes
    ----------
    best_start:
        The best start from a pyPESTO optimize result.
    criterion:
        The criterion that should be computed after the model is
        calibrated.
    minimize_method:
        The optimization method, which should take a :class:``Problem`` as its
        only required positional argument, and return a :class:``Result`` that
        contains an :class:``OptimizerResult``. Other arguments can be provided
        as keyword arguments, via ``minimize_options``. If `x_guess` is set,
        the method is additionally called with a ``startpoints`` keyword
        argument, as for :func:`pypesto.optimize.minimize`, if it and the
        problem's startpoint method accept one.
    minimize_options:
        Keyword argument options that will be passed on to `minimize_method`.
    minimize_result:
        A pyPESTO result with an `optimize` result.
    model:
        A PEtab Select model.
    model_id:
        The ID of the PEtab Select model.
    objective_customizer:
        A method that takes a :class:`pypesto.objective.AmiciObjective` as
        input, and makes changes to the objective in-place.
    postprocessor:
        A method that takes a :class:`ModelSelectionProblem` as input. For
        example, this can be a function that generates a waterfall
        plot. This postprocessor is applied at the end of the
        :meth:`ModelProblem.set_result` method.
    pypesto_problem:
        The pyPESTO problem for the model.
    valid:
        If `False`, the model will not be tested.
    x_guess:
        A single startpoint, that will be used as one of the
        startpoints in the multi-start optimization. Values are matched to
        the parameters of `pypesto_problem` by parameter ID. If not all
        estimated parameters can be matched, `x_guess` is ignored with a
        warning. If `minimize_options` contains ``startpoints``, those take
        precedence.
    startpoints:
        The startpoints derived from `x_guess`, in the free-parameter space
        of `pypesto_problem`, or ``None``.
    """

    def __init__(
        self,
        model: Model,
        criterion: Criterion,
        valid: bool = True,
        autorun: bool = True,
        x_guess: list[float] = None,
        minimize_options: dict = None,
        objective_customizer: OBJECTIVE_CUSTOMIZER_TYPE | None = None,
        postprocessor: Optional["TYPE_POSTPROCESSOR"] = None,
        model_to_pypesto_problem_method: Callable[[Any], Problem] = None,
        minimize_method: Callable[[Problem], Result] = None,
    ):
        """Construct then calibrate a model problem.

        See the class documentation for documentation of most parameters.

        Parameters
        ----------
        autorun:
            If ``False``, the model parameters will not be estimated. Allows
            users to manually call ``pypesto.optimize.minimize`` with custom
            options, then :meth:`set_result()`. To use `x_guess` in that
            case, pass ``startpoints=model_problem.startpoints``.

        TODO: constraints
        """
        self.model = model
        self.criterion = criterion
        self.valid = valid

        self.minimize_options = {}
        if minimize_options is not None:
            self.minimize_options = minimize_options
        self.minimize_method = minimize
        if minimize_method is not None:
            self.minimize_method = minimize_method

        self.model_id = self.model.model_id
        self.objective_customizer = objective_customizer
        self.postprocessor = postprocessor
        self.best_start = None
        self.minimize_result = None
        self.x_guess = x_guess

        self.model_to_pypesto_problem_method = model_to_pypesto_problem_method
        if model_to_pypesto_problem_method is None:
            self.model_to_pypesto_problem_method = model_to_pypesto_problem

        if self.valid:
            self.pypesto_problem = self.model_to_pypesto_problem_method(
                self.model
            )
            self.startpoints = None
            if self.x_guess is not None:
                self.startpoints = self._x_guess_to_startpoints()

            if self.objective_customizer is not None:
                self.objective_customizer(self.pypesto_problem.objective)

            # TODO autorun may be unnecessary now that the `minimize_options`
            # argument is implemented.
            if autorun:
                # If there are no estimated parameters, evaluate the objective
                # function and generate a fake optimization result.
                if not self.pypesto_problem.x_free_indices:
                    fake_result_start_time = time.time()
                    fake_result_fval = self.pypesto_problem.objective([])
                    fake_result_evaluation_time = (
                        time.time() - fake_result_start_time
                    )
                    self.set_result(
                        create_fake_pypesto_result_from_fval(
                            fval=fake_result_fval,
                            x_fixed_vals=self.pypesto_problem.x_fixed_vals,
                            evaluation_time=fake_result_evaluation_time,
                        )
                    )
                # TODO rename `minimize_options` to `minimize_kwargs`.
                # TODO or allow users to provide custom `minimize` methods?
                else:
                    self.set_result(self.minimize())

    def _x_guess_to_startpoints(self) -> np.ndarray | None:
        """Convert `x_guess` to startpoints for `pypesto_problem`.

        Values are matched by parameter ID, so this works for any parameter
        order and subset in `pypesto_problem`, e.g., for hierarchical
        problems without inner parameters.
        """
        petab_problem = petab_select.ui.model_to_petab(model=self.model)[
            PETAB_PROBLEM
        ]
        (corrected_x_guess,) = correct_x_guesses(
            x_guesses=[self.x_guess],
            model=self.model,
            petab_problem=petab_problem,
        )
        values = dict(
            zip(
                petab_problem.parameter_df.index,
                corrected_x_guess,
                strict=True,
            )
        )
        x_names = self.pypesto_problem.x_names
        free_ids = [x_names[i] for i in self.pypesto_problem.x_free_indices]
        if missing := [x_id for x_id in free_ids if x_id not in values]:
            warnings.warn(
                "Cannot construct a startpoint from `x_guess`: no value "
                f"for the estimated parameters {missing}. `x_guess` is "
                "ignored.",
                skip_file_prefixes=(_PYPESTO_DIR,),
            )
            return None
        return np.array([[values[x_id] for x_id in free_ids]], dtype=float)

    def minimize(self) -> Result:
        """Optimize the model.

        Returns
        -------
            The optimization result.
        """
        if isinstance(self.minimize_method, SacessMinimizeMethod):
            if self.startpoints is not None:
                raise ValueError(
                    "SaCeSS does not support startpoints, so `x_guess` "
                    "(e.g., from `startpoint_latest_mle=True`) cannot be "
                    "used with `SacessMinimizeMethod`."
                )
            return self.minimize_method(
                self.pypesto_problem,
                model_hash=self.model.hash,
                **self.minimize_options,
            )
        minimize_options = dict(self.minimize_options)
        if self.startpoints is not None:
            # as in `minimize`: an explicit (deprecated) `startpoint_method`
            #  takes precedence
            startpoint_method = minimize_options.get(
                "startpoint_method", self.pypesto_problem.startpoint_method
            )
            if startpoint_method is not None:
                startpoint_method = to_startpoint_method(startpoint_method)
            if isinstance(startpoint_method, NoStartpoints):
                # the optimizer doesn't use startpoints
                pass
            elif "startpoints" in minimize_options:
                warnings.warn(
                    "`minimize_options` contains `startpoints`, so "
                    "`x_guess` is ignored.",
                    skip_file_prefixes=(_PYPESTO_DIR,),
                )
            elif not _accepts_kwarg(self.minimize_method, "startpoints"):
                warnings.warn(
                    "`minimize_method` does not accept a `startpoints` "
                    "keyword argument, so `x_guess` is ignored.",
                    skip_file_prefixes=(_PYPESTO_DIR,),
                )
            elif not _accepts_kwarg(startpoint_method, "startpoints"):
                warnings.warn(
                    "The problem's `startpoint_method` does not accept a "
                    "`startpoints` keyword argument, so `x_guess` is "
                    "ignored.",
                    skip_file_prefixes=(_PYPESTO_DIR,),
                )
            else:
                minimize_options["startpoints"] = self.startpoints
        return self.minimize_method(
            self.pypesto_problem,
            **minimize_options,
        )

    def set_result(self, result: Result):
        """Postprocess a result.

        Parameters
        ----------
        result:
            A pyPESTO result with an `optimize` result.
        """
        self.minimize_result = result
        # TODO extract best parameter estimates, to use as start point for
        # subsequent models in model selection, for parameters in those models
        # that were estimated in this model.
        self.best_start = self.minimize_result.optimize_result.list[0]
        self.model.set_criterion(Criterion.NLLH, float(self.best_start.fval))
        self.model.compute_criterion(criterion=self.criterion)

        estimated_parameters = {
            id: float(value)
            for index, (id, value) in enumerate(
                zip(
                    self.pypesto_problem.x_names,
                    self.best_start.x,
                    strict=True,
                )
            )
            if index in self.pypesto_problem.x_free_indices
        }
        self.model.set_estimated_parameters(
            estimated_parameters=estimated_parameters,
            scaled=True,
        )

        if self.postprocessor is not None:
            self.postprocessor(self)


def create_fake_pypesto_result_from_fval(
    fval: float,
    x_fixed_vals: list[float],
    evaluation_time: float = 0.0,
) -> Result:
    """Create a result for problems with no estimated parameters.

    Parameters
    ----------
    fval:
        The objective function value.
    evaluation_time:
        CPU time taken to compute the objective function value.

    Returns
    -------
    The dummy result.
    """
    result = Result()

    optimizer_result = OptimizerResult(
        id="fake_result_for_problem_with_no_estimated_parameters",
        x=x_fixed_vals,
        fval=fval,
        grad=None,
        hess=None,
        res=None,
        sres=None,
        n_fval=1,
        n_grad=0,
        n_hess=0,
        n_res=0,
        n_sres=0,
        x0=x_fixed_vals,
        fval0=fval,
        history=None,
        exitflag=0,
        time=evaluation_time,
        message="Fake result for problem with no estimated parameters.",
    )

    result.optimize_result.append(optimizer_result)
    return result


def _accepts_kwarg(func: Callable, name: str) -> bool:
    """Check whether `func` accepts the keyword argument `name`."""
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        # signature unavailable; assume it does
        return True
    return name in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
