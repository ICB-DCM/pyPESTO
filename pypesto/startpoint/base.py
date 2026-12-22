"""Startpoint base classes."""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING

import numpy as np

from ..C import FVAL, GRAD
from ..objective import NegLogParameterPriors, ObjectiveBase
from ..util import _PYPESTO_DIR

if TYPE_CHECKING:
    import pypesto


class StartpointMethod(ABC):
    """Startpoint generation, in particular for multi-start optimization.

    Abstract base class, specific sampling method needs to be defined in
    sub-classes.
    """

    @abstractmethod
    def __call__(
        self,
        n_starts: int,
        problem: pypesto.problem.Problem,
        startpoints: np.ndarray | None = None,
    ) -> np.ndarray:
        """Generate startpoints.

        Parameters
        ----------
        n_starts: Number of starts.
        problem: Problem specifying e.g. dimensions, bounds, and guesses.
        startpoints:
            Explicit points to include in the startpoints, shape
            ``(k, problem.dim)`` with ``k <= n_starts``. Any remaining
            startpoints are generated as usual.

        Returns
        -------
        xs: Startpoints, shape (n_starts, n_par).
        """


class NoStartpoints(StartpointMethod):
    """Dummy class generating nan points. Useful if no startpoints needed."""

    def __call__(
        self,
        n_starts: int,
        problem: pypesto.problem.Problem,
        startpoints: np.ndarray | None = None,
    ) -> np.ndarray:
        """Generate a (n_starts, dim) nan matrix."""
        if startpoints is not None and len(startpoints) > 0:
            raise ValueError(
                "Explicit `startpoints` were provided, but the startpoint "
                "method is `NoStartpoints` (`startpoint_method=False`), "
                "which does not use startpoints."
            )
        startpoints = np.full(shape=(n_starts, problem.dim), fill_value=np.nan)
        return startpoints


class CheckedStartpoints(StartpointMethod, ABC):
    """Startpoints checked for function value and/or gradient finiteness."""

    def __init__(
        self,
        use_guesses: bool = True,
        check_fval: bool = False,
        check_grad: bool = False,
        max_resamples: int = 1000,
    ):
        """Initialize.

        Parameters
        ----------
        use_guesses:
            Whether to use guesses provided in the problem.
        check_fval:
            Whether to check function values at the startpoint, and resample
            if not finite.
        check_grad:
            Whether to check gradients at the startpoint, and resample
            if not finite.
        max_resamples:
            Maximum number of resamples per startpoint before raising an
            error, if ``check_fval`` or ``check_grad`` keep failing.
        """
        self.use_guesses: bool = use_guesses
        self.check_fval: bool = check_fval
        self.check_grad: bool = check_grad
        self.max_resamples: int = max_resamples

    def __call__(
        self,
        n_starts: int,
        problem: pypesto.problem.Problem,
        startpoints: np.ndarray | None = None,
    ) -> np.ndarray:
        """Generate checked startpoints."""
        dim = problem.dim

        # shape: (k, dim)
        x_explicit = (
            np.zeros(shape=(0, dim))
            if startpoints is None
            else validate_startpoints(
                startpoints, n_starts=n_starts, problem=problem
            )
        )

        # shape: (n_guesses, dim)
        x_guesses = np.zeros(shape=(0, dim))
        if self.use_guesses:
            x_guesses = problem.x_guesses

        x_have = np.vstack([x_explicit, x_guesses])
        lb, ub = problem.lb_init, problem.ub_init

        # number of required startpoints
        n_have = x_have.shape[0]
        n_required = n_starts - n_have

        if n_required <= 0:
            # surplus guesses are dropped
            return x_have[:n_starts, :]

        # apply startpoint method
        x_sampled = self.sample(
            n_starts=n_required, lb=lb, ub=ub, priors=problem.x_priors
        )
        xs = np.vstack([x_have, x_sampled])

        # check, resample and order startpoints
        xs = self.check_and_resample(
            xs=xs,
            lb=lb,
            ub=ub,
            objective=problem.objective,
            priors=problem.x_priors,
            n_explicit=x_explicit.shape[0],
        )

        return xs

    @abstractmethod
    def sample(
        self,
        n_starts: int,
        lb: np.ndarray,
        ub: np.ndarray,
        priors: NegLogParameterPriors | None = None,
    ) -> np.ndarray:
        """Actually sample startpoints.

        While in this implementation, `__call__` handles the checking of
        guesses and resampling, this method defines the actual sampling.

        Parameters
        ----------
        n_starts: Number of startpoints to generate.
        lb: Lower parameter bound.
        ub: Upper parameter bound.
        priors: Parameter priors, if available. Some sampling methods may
            utilize this information.

        Returns
        -------
        xs: Startpoints, shape (n_starts, n_par).
        """

    def check_and_resample(
        self,
        xs: np.ndarray,
        lb: np.ndarray,
        ub: np.ndarray,
        objective: ObjectiveBase,
        priors: NegLogParameterPriors | None = None,
        n_explicit: int = 0,
    ) -> np.ndarray:
        """Check sampled points for fval, grad, and potentially resample ones.

        Parameters
        ----------
        xs: Startpoints candidates, shape (n_starts, n_par).
        lb: Lower parameter bound.
        ub: Upper parameter bound.
        objective: Objective function, for evaluation.
        priors: Parameter priors, if available.
        n_explicit:
            Number of leading points in `xs` that were provided explicitly
            by the user. A warning is issued if any of them is replaced.

        Returns
        -------
        xs:
            Checked and potentially partially resampled startpoints,
            shape (n_starts, n_par).
        """
        if not self.check_fval and not self.check_grad:
            return xs

        if self.check_fval and not self.check_grad:
            sensi_orders = (0,)
        elif not self.check_fval and self.check_grad:
            sensi_orders = (1,)
        else:
            sensi_orders = 0, 1

        # track function values for ordering
        fvals = np.empty(shape=(xs.shape[0],))
        # indices of replaced explicit startpoints
        replaced_explicit = []

        # iterate over all startpoint candidates
        for ix, x in enumerate(xs):
            # evaluate candidate
            objective.initialize()
            ret = objective(x, sensi_orders=sensi_orders, return_dict=True)
            fvals[ix] = ret.get(FVAL, np.nan)

            # loop until all requested sensis are finite
            n_resamples = 0
            while True:
                # discontinue if all requested sensis are finite
                if (0 not in sensi_orders or np.isfinite(ret[FVAL])) and (
                    1 not in sensi_orders or np.isfinite(ret[GRAD]).all()
                ):
                    break

                if n_resamples >= self.max_resamples:
                    raise RuntimeError(
                        "Could not find a startpoint with finite objective "
                        f"value/gradient after {self.max_resamples} resamples."
                    )
                n_resamples += 1

                # resample a single point
                x = self.sample(n_starts=1, lb=lb, ub=ub, priors=priors)[0]

                # evaluate candidate
                objective.initialize()
                ret = objective(x, sensi_orders=sensi_orders, return_dict=True)
                fvals[ix] = ret.get(FVAL, np.nan)

            if n_resamples and ix < n_explicit:
                replaced_explicit.append(ix)

            # assign permissible value
            xs[ix] = x

        if replaced_explicit:
            warnings.warn(
                f"The provided startpoints with indices {replaced_explicit} "
                "have a non-finite objective function value or gradient and "
                "were replaced by newly sampled points.",
                skip_file_prefixes=(_PYPESTO_DIR,),
            )

        # sort startpoints by function value
        xs_order = np.argsort(fvals)
        xs = xs[xs_order, :]

        return xs


class FunctionStartpoints(CheckedStartpoints):
    """Define startpoints via callable.

    The callable should take the same arguments as the `__call__` method.
    """

    def __init__(
        self,
        function: Callable,
        use_guesses: bool = True,
        check_fval: bool = False,
        check_grad: bool = False,
        max_resamples: int = 1000,
    ):
        """Initialize.

        Parameters
        ----------
        function: The callable sampling startpoints.
        use_guesses, check_fval, check_grad, max_resamples:
            As in :class:`~pypesto.startpoint.CheckedStartpoints`.
        """
        super().__init__(
            use_guesses=use_guesses,
            check_fval=check_fval,
            check_grad=check_grad,
            max_resamples=max_resamples,
        )
        self.function: Callable = function

    def sample(
        self,
        n_starts: int,
        lb: np.ndarray,
        ub: np.ndarray,
        priors: NegLogParameterPriors | None = None,
    ) -> np.ndarray:
        """Call function."""
        return self.function(n_starts=n_starts, lb=lb, ub=ub, priors=priors)


def validate_startpoints(
    startpoints: np.ndarray | Iterable[Iterable[float]],
    n_starts: int,
    problem: pypesto.problem.Problem,
    check_bounds: bool = True,
) -> np.ndarray:
    """Check explicitly provided startpoints.

    Raises if `startpoints` does not have shape ``(k, problem.dim)`` with
    ``k <= n_starts``, or contains non-finite values. Warns if any startpoint
    violates the bounds of `problem`, if `check_bounds` is set.

    Parameters
    ----------
    startpoints: The startpoints, in the free-parameter space of `problem`.
    n_starts: The total number of startpoints.
    problem: The problem the startpoints are for.
    check_bounds: Whether to warn about startpoints violating the bounds.

    Returns
    -------
    The startpoints as a float array of shape ``(k, problem.dim)``.
    """
    dim = problem.dim
    xs = np.asarray(startpoints, dtype=float)
    if xs.size == 0:
        return np.zeros(shape=(0, dim))
    if xs.ndim != 2 or xs.shape[1] != dim:
        raise ValueError(
            f"`startpoints` must have shape (k, {dim}), got {xs.shape}."
        )
    if xs.shape[0] > n_starts:
        raise ValueError(
            f"Got {xs.shape[0]} startpoints, but only {n_starts} starts "
            "were requested."
        )
    if not np.all(np.isfinite(xs)):
        raise ValueError("`startpoints` must be finite.")
    if check_bounds and (np.any(xs < problem.lb) or np.any(xs > problem.ub)):
        warnings.warn(
            "Some of the provided startpoints violate the bounds of the "
            "problem.",
            skip_file_prefixes=(_PYPESTO_DIR,),
        )
    return xs


def to_startpoint_method(
    maybe_startpoint_method: StartpointMethod | Callable | bool,
) -> StartpointMethod:
    """Create StartpointMethod instance if possible, otherwise raise.

    Parameters
    ----------
    maybe_startpoint_method:
        A StartpointMethod instance, or a Callable as expected by
        FunctionStartpoints.

    Returns
    -------
    startpoint_method:
        A StartpointMethod instance.

    Raises
    ------
    TypeError if arguments cannot be converted to a StartpointMethod.
    """
    if isinstance(maybe_startpoint_method, StartpointMethod):
        return maybe_startpoint_method
    if isinstance(maybe_startpoint_method, Callable):
        return FunctionStartpoints(maybe_startpoint_method)
    if maybe_startpoint_method is False:
        return NoStartpoints()
    raise TypeError(
        "Could not parse startpoint method of type "
        f"{type(maybe_startpoint_method)} to a StartpointMethod.",
    )
