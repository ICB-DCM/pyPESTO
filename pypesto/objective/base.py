import copy
import functools
import inspect
import logging
import warnings
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

from ..C import FVAL, GRAD, HESS, MODE_FUN, MODE_RES, RES, SRES, ModeType
from ..history import NoHistory, create_history
from .pre_post_process import FixedParametersProcessor, PrePostProcessor

ResultDict = dict[str, float | np.ndarray | dict]

logger = logging.getLogger(__name__)


class ObjectiveBase(ABC):
    """
    Abstract objective class.

    The objective class is a simple wrapper around the objective function,
    giving a standardized way of calling. Apart from that, it manages several
    things including fixing of parameters and history.

    The objective function is assumed to be in the format of a cost function,
    log-likelihood function, or log-posterior function. These functions are
    subject to minimization. For profiling and sampling, the sign is internally
    flipped, all returned and stored values are however given as returned
    by this objective function. If maximization is to be performed, the sign
    should be flipped before creating the objective function.

    Many points can be evaluated at once with :meth:`call_batch`. By
    default, the points are evaluated one after the other. An objective that
    can evaluate many points together, e.g. in parallel or vectorized,
    overrides :meth:`call_unprocessed_batch`; :attr:`has_native_batch` then
    tells callers, e.g. samplers, that evaluating points together pays off.

    Parameters
    ----------
    x_names:
        Parameter names that can be optionally used in, e.g., history or
        gradient checks.

    Attributes
    ----------
    history:
        For storing the call history. Initialized by the methods, e.g. the
        optimizer, in `initialize_history()`.
    pre_post_processor:
        Preprocess input values to and postprocess output values from
        __call__. Configured in `update_from_problem()`.
    """

    def __init__(
        self,
        x_names: Sequence[str] | None = None,
    ):
        self._x_names = x_names

        self.pre_post_processor = PrePostProcessor()
        self.history = NoHistory()

    # The following has_ properties can be used to find out what values
    # the objective supports.
    @property
    def has_fun(self) -> bool:
        """Check whether function is defined."""
        return self.check_sensi_orders((0,), MODE_FUN)

    @property
    def has_grad(self) -> bool:
        """Check whether gradient is defined."""
        return self.check_sensi_orders((1,), MODE_FUN)

    @property
    def has_hess(self) -> bool:
        """Check whether Hessian is defined."""
        return self.check_sensi_orders((2,), MODE_FUN)

    @property
    def has_hessp(self) -> bool:
        """Check whether Hessian-vector product is defined."""
        # Not supported yet
        return False

    @property
    def has_res(self) -> bool:
        """Check whether residuals are defined."""
        return self.check_sensi_orders((0,), MODE_RES)

    @property
    def has_sres(self) -> bool:
        """Check whether residual sensitivities are defined."""
        return self.check_sensi_orders((1,), MODE_RES)

    @property
    def has_native_batch(self) -> bool:
        """Check whether the objective evaluates batches of points natively.

        That is, whether :meth:`call_batch` evaluates the points together
        (e.g. in parallel or vectorized), via an override of
        :meth:`call_unprocessed_batch`, rather than one after the other.
        Every objective supports :meth:`call_batch`; this only tells callers
        whether collecting points into batches is worthwhile.

        An override of :meth:`call_unprocessed_batch` is ignored in a
        subclass that overrides :meth:`call_unprocessed` again, as it would
        not evaluate the subclass' objective function (and likewise
        :meth:`call_batch` and :meth:`__call__`).
        """
        cls = type(self)
        return (
            _defining_class(cls, "call_unprocessed_batch") is not ObjectiveBase
            and not _overridden_below(
                cls, "call_unprocessed_batch", "call_unprocessed"
            )
            and not _overridden_below(cls, "call_batch", "__call__")
        )

    @property
    def x_names(self) -> list[str] | None:
        """Parameter names."""
        if self._x_names is None:
            return self._x_names

        # change from numpy array with `str_` dtype to list with `str` dtype
        # to avoid issues when writing to hdf (and correctness of typehint)
        return [
            str(name)
            for name in self.pre_post_processor.reduce(
                np.asarray(self._x_names)
            )
        ]

    def initialize(self):
        """
        Initialize the objective function.

        This function is used at the beginning of an analysis, e.g.
        optimization, and can e.g. reset the objective memory.
        By default does nothing.
        """

    def create_history(self, id, x_names, options):
        """See `history.generate.create_history` documentation."""
        return create_history(id, x_names, options)

    def __call__(
        self,
        x: np.ndarray,
        sensi_orders: tuple[int, ...] = (0,),
        mode: ModeType = MODE_FUN,
        return_dict: bool = False,
        **kwargs,
    ) -> float | np.ndarray | tuple | ResultDict:
        """
        Obtain arbitrary sensitivities.

        This is the central method which is always called, also by the
        get_* methods.

        There are different ways in which an optimizer calls the objective
        function, and in how the objective function provides information
        (e.g. derivatives via separate functions or along with the function
        values). The different calling modes increase efficiency in space
        and time and make the objective flexible.

        Parameters
        ----------
        x:
            The parameters for which to evaluate the objective function.
        sensi_orders:
            Specifies which sensitivities to compute, e.g. (0,1) -> fval, grad.
        mode:
            Whether to compute function values or residuals.
        return_dict:
            If False (default), the result is a Tuple of the requested values
            in the requested order. Tuples of length one are flattened.
            If True, instead a dict is returned which can carry further
            information.

        Returns
        -------
        result:
            By default, this is a tuple of the requested function values
            and derivatives in the requested order (if only 1 value, the tuple
            is flattened). If `return_dict`, then instead a dict is returned
            with function values and derivatives indicated by ids.
        """
        # copy parameter vector to prevent side effects
        # np.array creates a copy of x already
        x = np.array(x)

        # check input
        self._check_call(sensi_orders=sensi_orders, mode=mode)

        # pre-process
        x_full = self.pre_post_processor.preprocess(x=x)

        # compute result
        kwargs = self._add_return_dict(
            self.call_unprocessed, kwargs, return_dict
        )
        result = self.call_unprocessed(
            x=x_full, sensi_orders=sensi_orders, mode=mode, **kwargs
        )

        # post-process, update history, map to output format
        return self._finalize(
            x=x,
            result=result,
            sensi_orders=sensi_orders,
            mode=mode,
            return_dict=return_dict,
        )

    def call_batch(
        self,
        xs: Sequence[np.ndarray] | np.ndarray,
        sensi_orders: tuple[int, ...] = (0,),
        mode: ModeType = MODE_FUN,
        return_dict: bool = False,
        **kwargs,
    ) -> list[float | np.ndarray | tuple | ResultDict]:
        """
        Evaluate the objective at many points.

        Equivalent to ``[self(x, sensi_orders, mode, return_dict, **kwargs)
        for x in xs]``: every point goes through the same pre- and
        post-processing (e.g. fixed parameters) as in :meth:`__call__`, and
        is recorded in the history as a single call would be, in the order
        of ``xs``. The points are however handed to
        :meth:`call_unprocessed_batch` together, which an objective can
        override to evaluate them together, e.g. in parallel or vectorized
        (see :attr:`has_native_batch`).

        Parameters
        ----------
        xs:
            The parameter vectors at which to evaluate the objective
            function, shape ``(n_points, dim)``.
        sensi_orders:
            Specifies which sensitivities to compute, e.g. (0,1) -> fval, grad.
        mode:
            Whether to compute function values or residuals.
        return_dict:
            Format of the result of each point, see :meth:`__call__`.
        kwargs:
            Further keyword arguments, passed on for every point.

        Returns
        -------
        results:
            One result per point, each in the format of :meth:`__call__`.
            For the default ``sensi_orders=(0,)`` and ``mode=MODE_FUN``,
            these are the function values, e.g.
            ``np.asarray(objective.call_batch(xs))``.
        """
        if _overridden_below(type(self), "call_batch", "__call__"):
            # an override of `__call__` defines the evaluation
            return [
                self(x, sensi_orders, mode, return_dict, **kwargs) for x in xs
            ]
        if len(xs) == 0:
            return []
        # copy parameter vectors to prevent side effects
        xs = np.array(xs)
        if xs.ndim != 2:
            raise ValueError(
                "`xs` must be a sequence of parameter vectors, i.e. of shape "
                f"(n_points, dim), but has shape {xs.shape}."
            )

        self._check_call(sensi_orders=sensi_orders, mode=mode)

        xs_full = np.array(
            [self.pre_post_processor.preprocess(x=x) for x in xs]
        )
        results = self._call_unprocessed_batch(
            xs=xs_full,
            sensi_orders=sensi_orders,
            mode=mode,
            return_dict=return_dict,
            **kwargs,
        )
        return [
            self._finalize(
                x=x,
                result=result,
                sensi_orders=sensi_orders,
                mode=mode,
                return_dict=return_dict,
            )
            for x, result in zip(xs, results, strict=True)
        ]

    def _check_call(self, sensi_orders: tuple[int, ...], mode: ModeType):
        """Check that the objective can be called as requested."""
        if not self.check_mode(mode):
            raise ValueError(
                f"This Objective cannot be called with mode={mode}."
            )
        if not self.check_sensi_orders(sensi_orders, mode):
            raise ValueError(
                f"This Objective cannot be called with "
                f"sensi_orders= {sensi_orders} and mode={mode}."
            )

    @staticmethod
    def _add_return_dict(
        call_unprocessed, kwargs: dict, return_dict: bool
    ) -> dict:
        """Pass `return_dict` on, if `call_unprocessed` takes it."""
        if "return_dict" in inspect.signature(call_unprocessed).parameters:
            return {**kwargs, "return_dict": return_dict}
        warnings.warn(
            "Please add `return_dict` to the argument list of your "
            "objective's `call_unprocessed` method.",
            DeprecationWarning,
            stacklevel=1,
        )
        return kwargs

    def _finalize(
        self,
        x: np.ndarray,
        result: ResultDict,
        sensi_orders: tuple[int, ...],
        mode: ModeType,
        return_dict: bool,
    ) -> float | np.ndarray | tuple | ResultDict:
        """Post-process a result, record it, and map it to the output."""
        # post-process
        result = self.pre_post_processor.postprocess(result=result)

        # update history
        self.history.update(
            x=x, sensi_orders=sensi_orders, mode=mode, result=result
        )

        # map to output format
        if not return_dict:
            result = ObjectiveBase.output_to_tuple(
                sensi_orders=sensi_orders, mode=mode, **result
            )

        return result

    @abstractmethod
    def call_unprocessed(
        self,
        x: np.ndarray,
        sensi_orders: tuple[int, ...],
        mode: ModeType,
        return_dict: bool,
        **kwargs,
    ) -> ResultDict:
        """
        Call objective function without pre- or post-processing and formatting.

        Parameters
        ----------
        x:
            The parameters for which to evaluate the objective function.
        sensi_orders:
            Specifies which sensitivities to compute, e.g. (0,1) -> fval, grad.
        mode:
            Whether to compute function values or residuals.
        return_dict:
            Whether the user requested additional information. Objectives can
            use this to determine whether to e.g. return "full" or "minimal"
            information.

        Returns
        -------
        result:
            A dict containing the results.
        """

    def call_unprocessed_batch(
        self,
        xs: np.ndarray,
        sensi_orders: tuple[int, ...],
        mode: ModeType,
        return_dict: bool,
        **kwargs,
    ) -> Sequence[ResultDict]:
        """
        Call objective function at many points, without pre/post-processing.

        The batch counterpart of :meth:`call_unprocessed`, used by
        :meth:`call_batch`. By default, it evaluates the points one after
        the other via :meth:`call_unprocessed`. Override it to evaluate the
        points together, e.g. in parallel or vectorized. Points whose
        evaluation fails should yield a result with non-finite values
        (e.g. ``fval=np.inf``), as :meth:`call_unprocessed` would, rather
        than fail the whole batch.

        Parameters
        ----------
        xs:
            The full parameter vectors (i.e. including fixed parameters),
            shape ``(n_points, dim_full)``.
        sensi_orders, mode, return_dict, kwargs:
            See :meth:`call_unprocessed`, the same for every point.

        Returns
        -------
        results:
            One result dict per point, in the order of ``xs``.
        """
        kwargs = self._add_return_dict(
            self.call_unprocessed, kwargs, return_dict
        )
        return [
            self.call_unprocessed(
                x=x, sensi_orders=sensi_orders, mode=mode, **kwargs
            )
            for x in xs
        ]

    def _call_unprocessed_batch(
        self,
        xs: np.ndarray,
        sensi_orders: tuple[int, ...],
        mode: ModeType,
        return_dict: bool,
        **kwargs,
    ) -> list[ResultDict]:
        """Call :meth:`call_unprocessed_batch`, if it applies, and check.

        An override of :meth:`call_unprocessed_batch` does not apply in a
        subclass which overrides :meth:`call_unprocessed` again; then the
        points are evaluated one after the other.
        """
        call_unprocessed_batch = self.call_unprocessed_batch
        if _overridden_below(
            type(self), "call_unprocessed_batch", "call_unprocessed"
        ):
            call_unprocessed_batch = functools.partial(
                ObjectiveBase.call_unprocessed_batch, self
            )
        results = list(
            call_unprocessed_batch(
                xs=xs,
                sensi_orders=sensi_orders,
                mode=mode,
                return_dict=return_dict,
                **kwargs,
            )
        )
        if len(results) != len(xs):
            raise ValueError(
                f"`call_unprocessed_batch` of {type(self).__name__} returned "
                f"{len(results)} results for {len(xs)} points."
            )
        return results

    def check_mode(self, mode: ModeType) -> bool:
        """
        Check if the objective is able to compute in the requested mode.

        Either `check_mode` or the `fun_...` functions
        must be overwritten in derived classes.

        Parameters
        ----------
        mode:
            Whether to compute function values or residuals.

        Returns
        -------
        flag:
            Boolean indicating whether mode is supported
        """
        if mode == MODE_FUN:
            return self.has_fun
        elif mode == MODE_RES:
            return self.has_res
        else:
            raise ValueError(f"Unknown mode {mode}.")

    def get_config(self) -> dict:
        """
        Get the configuration information of the objective function.

        Return it as a dictionary.
        """
        info = {"type": self.__class__.__name__}
        return info

    def check_sensi_orders(
        self,
        sensi_orders: tuple[int, ...],
        mode: ModeType,
    ) -> bool:
        """
        Check if the objective is able to compute the requested sensitivities.

        Either `check_sensi_orders` or the `fun_...` functions
        must be overwritten in derived classes.

        Parameters
        ----------
        sensi_orders:
            Specifies which sensitivities to compute, e.g. (0,1) -> fval, grad.
        mode:
            Whether to compute function values or residuals.

        Returns
        -------
        flag:
            Boolean indicating whether combination of sensi_orders and mode
            is supported
        """
        if not sensi_orders:
            return True

        if (
            mode == MODE_FUN
            and (
                0 in sensi_orders
                and not self.has_fun
                or 1 in sensi_orders
                and not self.has_grad
                or 2 in sensi_orders
                and not self.has_hess
                or max(sensi_orders) > 2
            )
        ) or (
            mode == MODE_RES
            and (
                0 in sensi_orders
                and not self.has_res
                or 1 in sensi_orders
                and not self.has_sres
                or max(sensi_orders) > 1
            )
        ):
            return False

        return True

    @staticmethod
    def output_to_tuple(
        sensi_orders: tuple[int, ...],
        mode: ModeType,
        **kwargs: float | np.ndarray,
    ) -> tuple:
        """
        Return values as requested by the caller.

        Usually only a subset of outputs is demanded. One output is returned
        as-is, more than one output are returned as a tuple in order (fval,
        grad, hess).
        """
        output = ()
        if mode == MODE_FUN:
            if 0 in sensi_orders:
                output += (kwargs[FVAL],)
            if 1 in sensi_orders:
                output += (kwargs[GRAD],)
            if 2 in sensi_orders:
                output += (kwargs[HESS],)
        elif mode == MODE_RES:
            if 0 in sensi_orders:
                output += (kwargs[RES],)
            if 1 in sensi_orders:
                output += (kwargs[SRES],)
        if len(output) == 1:
            output = output[0]
        return output

    # The following are convenience functions for getting specific outputs.
    def get_fval(self, x: np.ndarray) -> float:
        """Get the function value at x."""
        fval = self(x, (0,), MODE_FUN)
        return fval

    def get_grad(self, x: np.ndarray) -> np.ndarray:
        """Get the gradient at x."""
        grad = self(x, (1,), MODE_FUN)
        return grad

    def get_hess(self, x: np.ndarray) -> np.ndarray:
        """Get the Hessian at x."""
        hess = self(x, (2,), MODE_FUN)
        return hess

    def get_res(self, x: np.ndarray) -> np.ndarray:
        """Get the residuals at x."""
        res = self(x, (0,), MODE_RES)
        return res

    def get_sres(self, x: np.ndarray) -> np.ndarray:
        """Get the residual sensitivities at x."""
        sres = self(x, (1,), MODE_RES)
        return sres

    def update_from_problem(
        self,
        dim_full: int,
        x_free_indices: Sequence[int],
        x_fixed_indices: Sequence[int],
        x_fixed_vals: Sequence[float],
    ):
        """
        Handle fixed parameters.

        Later, the objective will be given parameter vectors x of dimension
        dim, which have to be filled up with fixed parameter values to form
        a vector of dimension dim_full >= dim. This vector is then used to
        compute function value and derivatives. The derivatives must later
        be reduced again to dimension dim.

        This is so as to make the fixing of parameters transparent to the
        caller.

        The methods preprocess, postprocess are overwritten for the above
        functionality, respectively.

        Parameters
        ----------
        dim_full:
            Dimension of the full vector including fixed parameters.
        x_free_indices:
            Vector containing the indices (zero-based) of free parameters
            (complimentary to x_fixed_indices).
        x_fixed_indices:
            Vector containing the indices (zero-based) of parameter components
            that are not to be optimized.
        x_fixed_vals:
            Vector of the same length as x_fixed_indices, containing the values
            of the fixed parameters.
        """
        self.pre_post_processor = FixedParametersProcessor(
            dim_full=dim_full,
            x_free_indices=x_free_indices,
            x_fixed_indices=x_fixed_indices,
            x_fixed_vals=x_fixed_vals,
        )

    def check_grad_multi_eps(
        self,
        *args,
        multi_eps: Iterable | None = None,
        label: str = "rel_err",
        **kwargs,
    ):
        """
        Compare gradient evaluation.

        Equivalent to the `ObjectiveBase.check_grad` method, except multiple
        finite difference step sizes are tested. The result contains the
        lowest finite difference for each parameter, and the corresponding
        finite difference step size.

        Parameters
        ----------
        All `ObjectiveBase.check_grad` method parameters.
        multi_eps:
            The finite difference step sizes to be tested.
        label:
            The label of the column that will be minimized for each parameter.
            Valid options are the column labels of the dataframe returned by
            the `ObjectiveBase.check_grad` method.
        """
        if "eps" in kwargs:
            raise KeyError(
                "Please use the `multi_eps` (not the `eps`) argument with "
                "`check_grad_multi_eps` to specify step sizes."
            )

        if multi_eps is None:
            multi_eps = {1e-1, 1e-3, 1e-5, 1e-7, 1e-9}

        results = {}
        for eps in multi_eps:
            results[eps] = self.check_grad(*args, **kwargs, eps=eps)

        # The combined result is, for each parameter, the gradient check from
        # the step size (`eps`) that produced the smallest error (`label`).
        combined_result = None
        for eps, result in results.items():
            result["eps"] = eps
            if combined_result is None:
                combined_result = result
                continue
            # Replace rows in `combined_result` with corresponding rows
            # in `result` that have an improved value in column `label`.
            mask_improvements = result[label] < combined_result[label]
            combined_result.loc[mask_improvements, :] = result.loc[
                mask_improvements, :
            ]

        return combined_result

    def check_grad(
        self,
        x: np.ndarray,
        x_indices: Sequence[int] = None,
        eps: float = 1e-5,
        verbosity: int = 1,
        mode: ModeType = MODE_FUN,
        order: int = 0,
        detailed: bool = False,
    ) -> pd.DataFrame:
        """
        Compare an analytic derivative against finite differences.

        The derivative of order ``order + 1`` reported by the objective is
        compared against finite differences of the derivative of order
        ``order``. For ``order=0`` that is the gradient against finite
        differences of the function value; for ``order=1`` the Hessian
        against finite differences of the gradient.

        Parameters
        ----------
        x:
            The parameters for which to evaluate the derivatives.
        x_indices:
            Indices for which to compute derivatives. Default: all.
        eps:
            Finite differences step size.
        verbosity:
            Level of verbosity for function output.
            0: no output,
            1: summary for all parameters,
            2: summary for individual parameters.
        mode:
            Residual (MODE_RES) or objective function value (MODE_FUN)
            computation mode.
        order:
            Derivative order to check, either gradient (0) or Hessian (1).
        detailed:
            Toggle whether additional values are returned. Additional values
            are the differenced quantity, and the central difference weighted
            by the difference in output from all methods (standard deviation
            and mean).

        Returns
        -------
        result:
            The checked derivative, finite difference approximations and error
            estimates. For historical reasons the column holding the checked
            derivative is named ``grad`` and the columns holding the
            differenced quantity are named ``fval``, ``fval_p`` and ``fval_m``
            at every order, so at ``order=1`` ``grad`` holds Hessian columns
            and ``fval`` holds the gradient.
        """
        if x_indices is None:
            x_indices = list(range(len(x)))

        # derivatives of order `order` (differenced below) and `order + 1`
        # (compared against those differences)
        deriv_lo, deriv_hi = self(x, (order, order + 1), mode)

        deriv_hi_list = []
        fd_f_list = []
        fd_b_list = []
        fd_c_list = []
        fd_err_list = []
        abs_err_list = []
        rel_err_list = []

        if detailed:
            deriv_lo_p_list = []
            deriv_lo_m_list = []
            std_check_list = []
            mean_check_list = []

        # loop over indices
        for ix in x_indices:
            # forward (plus) point
            x_p = copy.deepcopy(x)
            x_p[ix] += eps
            deriv_lo_p = self(x_p, (order,), mode)

            # backward (minus) point
            x_m = copy.deepcopy(x)
            x_m[ix] -= eps
            deriv_lo_m = self(x_m, (order,), mode)

            # finite differences
            fd_f_ix = (deriv_lo_p - deriv_lo) / eps
            fd_b_ix = (deriv_lo - deriv_lo_m) / eps
            fd_c_ix = (deriv_lo_p - deriv_lo_m) / (2 * eps)

            # derivative of order `order + 1` in direction ix
            deriv_hi_ix = (
                deriv_hi[ix] if deriv_hi.ndim == 1 else deriv_hi[:, ix]
            )

            # errors
            fd_err_ix = abs(fd_f_ix - fd_b_ix)
            abs_err_ix = abs(deriv_hi_ix - fd_c_ix)
            rel_err_ix = abs(abs_err_ix / (fd_c_ix + eps))

            if detailed:
                std_check_ix = (deriv_hi_ix - fd_c_ix) / np.std(
                    [fd_f_ix, fd_b_ix, fd_c_ix]
                )
                mean_check_ix = abs(deriv_hi_ix - fd_c_ix) / np.mean(
                    [
                        abs(fd_f_ix - fd_b_ix),
                        abs(fd_f_ix - fd_c_ix),
                        abs(fd_b_ix - fd_c_ix),
                    ]
                )

            # log for dimension ix
            if verbosity > 1:
                logger.info(
                    f"index:    {ix}\n"
                    f"grad:     {deriv_hi_ix}\n"
                    f"fd_f:     {fd_f_ix}\n"
                    f"fd_b:     {fd_b_ix}\n"
                    f"fd_c:     {fd_c_ix}\n"
                    f"fd_err:   {fd_err_ix}\n"
                    f"abs_err:  {abs_err_ix}\n"
                    f"rel_err:  {rel_err_ix}\n"
                )

            # append to lists
            deriv_hi_list.append(deriv_hi_ix)
            fd_f_list.append(fd_f_ix)
            fd_b_list.append(fd_b_ix)
            fd_c_list.append(fd_c_ix)
            fd_err_list.append(np.mean(fd_err_ix))
            abs_err_list.append(np.mean(abs_err_ix))
            rel_err_list.append(np.mean(rel_err_ix))
            if detailed:
                deriv_lo_p_list.append(deriv_lo_p)
                deriv_lo_m_list.append(deriv_lo_m)
                std_check_list.append(std_check_ix)
                mean_check_list.append(mean_check_ix)

        # create data dictionary for dataframe
        data = {
            "grad": deriv_hi_list,
            "fd_f": fd_f_list,
            "fd_b": fd_b_list,
            "fd_c": fd_c_list,
            "fd_err": fd_err_list,
            "abs_err": abs_err_list,
            "rel_err": rel_err_list,
        }

        # update data dictionary if detailed output is requested
        if detailed:
            prefix_data = {
                "fval": [deriv_lo] * len(x_indices),
                "fval_p": deriv_lo_p_list,
                "fval_m": deriv_lo_m_list,
            }
            std_str = "(grad-fd_c)/std({fd_f,fd_b,fd_c})"
            mean_str = "|grad-fd_c|/mean(|fd_f-fd_b|,|fd_f-fd_c|,|fd_b-fd_c|)"
            postfix_data = {
                std_str: std_check_list,
                mean_str: mean_check_list,
            }
            data = {**prefix_data, **data, **postfix_data}

        # create dataframe
        result = pd.DataFrame(
            data=data,
            index=[
                self.x_names[ix] if self.x_names is not None else f"x_{ix}"
                for ix in x_indices
            ],
        )

        # log full result
        if verbosity > 0:
            logger.info(result)

        return result

    def check_gradients_match_finite_differences(
        self,
        *args,
        x: np.ndarray = None,
        x_free: Sequence[int] = None,
        rtol: float = 1e-2,
        atol: float = 1e-3,
        mode: ModeType = None,
        order: int = 0,
        multi_eps=None,
        **kwargs,
    ) -> bool:
        """Check if gradients match finite differences (FDs).

        Parameters
        ----------
        x: The parameters for which to evaluate the gradient. Has to be given
            in this objective's parameter space, i.e. without the parameters
            that are fixed in the :class:`pypesto.Problem`.
        x_free: Indices of ``x`` for which to compute gradients.
            Default: all.
        rtol: relative error tolerance
        atol: absolute error tolerance
        mode: function values or residuals
        order: derivative order to check, 0 for gradient, 1 for Hessian
        multi_eps: multiple test step width for FDs

        Returns
        -------
        bool
            Indicates whether gradients match (True) FDs or not (False)
        """
        par = np.asarray(x)
        if x_free is not None:
            # the objective is evaluated at the full vector `x`; finite
            #  differences are only computed for the `x_free` indices
            kwargs["x_indices"] = x_free
        dfs = []

        if mode is None:
            # second order derivatives (order == 1) are only defined for
            # MODE_FUN (there are no second order residual sensitivities)
            modes = [MODE_FUN] if order == 1 else [MODE_FUN, MODE_RES]
        else:
            modes = [mode]

        if multi_eps is None:
            multi_eps = np.array([10 ** (-i) for i in range(3, 9)])

        for mode in modes:
            try:
                dfs.append(
                    self.check_grad_multi_eps(
                        par,
                        *args,
                        **kwargs,
                        mode=mode,
                        order=order,
                        multi_eps=multi_eps,
                    )
                )
            except (RuntimeError, ValueError):
                # Might happen in case PEtab problem not well defined or
                # fails for specified tolerances in forward sensitivities
                return False

        return all(
            any(
                [
                    np.all(
                        (mode_df.rel_err.values < rtol)
                        | (mode_df.abs_err.values < atol)
                    ),
                ]
            )
            for mode_df in dfs
        )


def _defining_class(cls: type, name: str) -> type | None:
    """Get the class in the MRO of `cls` that defines the attribute `name`."""
    return next((c for c in cls.__mro__ if name in c.__dict__), None)


def _overridden_below(cls: type, batch_name: str, single_name: str) -> bool:
    """Check whether a batch method of `cls` misses an override.

    I.e. whether the point-wise method `single_name` is overridden in a
    subclass of the class that defines the batch method `batch_name`, such
    that the batch method would not evaluate what the point-wise method does.
    """
    batch_cls = _defining_class(cls, batch_name)
    single_cls = _defining_class(cls, single_name)
    return single_cls is not batch_cls and issubclass(single_cls, batch_cls)
