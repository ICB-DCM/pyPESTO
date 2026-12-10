"""Objective function of a PEtab problem simulated by sbmlsim-core."""

from __future__ import annotations

import copy
import logging
import tempfile
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ...C import (
    FVAL,
    GRAD,
    HESS,
    LIN,
    LOG,
    LOG10,
    MODE_FUN,
    MODE_RES,
    RES,
    SRES,
    X_NAMES,
    ModeType,
)
from ..base import ObjectiveBase

try:
    import sbmlsim_core
    from sbmlsim_core import petab as sbmlsim_petab
except ImportError:
    sbmlsim_core = None
    sbmlsim_petab = None

if TYPE_CHECKING:
    from petab import v1, v2

logger = logging.getLogger(__name__)

#: The jacobians sbmlsim-core gives, see :class:`SbmlsimObjective`.
JACOBIANS = ("sensitivities", "central_differences", "difference_quotient")


class SbmlsimObjective(ObjectiveBase):
    """Negative log-likelihood of a PEtab problem, simulated by sbmlsim-core.

    `sbmlsim-core <https://github.com/matthiaskoenig/sbmlsim-core>`_ reads a
    PEtab v2 problem, compiles its models together with its observables and
    noise formulas to native code and integrates them with CVODE in Rust.
    Every evaluation of this objective is a single batch of the engine: the
    simulations of all experiments run in parallel on the thread pool of the
    engine, with the GIL released, and the value, the gradient and the
    residuals of a point are read off the same simulations.

    The objective is the negative log-likelihood of PEtab, as for
    :class:`pypesto.objective.AmiciObjective`. Priors of the parameter table
    are not part of it: :meth:`pypesto.petab.PetabImporter.create_problem`
    adds them as a separate prior term, which is why
    :func:`petab_files` removes them from the problem handed to sbmlsim-core.

    The objective provides function values, gradients and residuals with
    their sensitivities, and, for second order, the Gauss-Newton
    approximation of the Hessian (the Fisher information matrix of the
    residuals). By default, the derivatives come from the forward
    sensitivities of the experiments,
    accurate to the tolerances of the integrator, which sbmlsim-core carries
    across events, discontinuities (e.g. ``piecewise``) and steady states.
    It gives no sensitivities for experiments with algebraic rules or
    delays: the derivatives of such a problem are central differences, with
    a warning.

    Copies of the objective (:func:`copy.deepcopy`) share the compiled
    problem, whose evaluations are thread-safe. Pickling (for
    :class:`pypesto.engine.SbmlsimEngine` and
    :class:`pypesto.engine.MultiProcessEngine`) compiles the problem again
    in the receiving process, with ``threads`` threads, from the disk cache
    of sbmlsim-core. :class:`pypesto.engine.SbmlsimEngine` splits the CPUs
    between processes and these threads.

    Parameters
    ----------
    files:
        The contents of the files of a PEtab v2 problem, by their paths
        relative to the YAML file, e.g. from :func:`petab_files`.
    yaml:
        The path of the YAML file of the problem in ``files``.
    x_ids:
        The parameter IDs of the parameter vector the objective is called
        with, including fixed parameters. Every parameter that the PEtab
        problem estimates must be among them; other parameters are held at
        their nominal values. Defaults to the estimated parameters of the
        PEtab problem.
    x_scales:
        The scale (``'lin'``, ``'log'`` or ``'log10'``) of every entry of
        ``x_ids``. The objective takes the parameters on these scales and
        returns its derivatives with respect to them. Defaults to the scales
        sbmlsim-core searches the parameters on (``'log10'`` for positive,
        finite bounds, ``'lin'`` otherwise) if ``x_ids`` is not given, and
        to linear scale otherwise.
    x_names:
        The names of the parameters. Defaults to ``x_ids``.
    jacobian:
        Where the derivatives come from: ``'sensitivities'``, the forward
        sensitivities, accurate to the tolerances of the integrator,
        ``'central_differences'``, central differences over a relative step
        of ``1e-3`` (accurate to about ``1e-6``, two simulations per
        parameter and experiment), or ``'difference_quotient'``, forward
        differences over the same step (accurate to about ``1e-3``, one
        simulation per parameter and experiment). By default, the forward
        sensitivities, and the central differences for a problem whose
        experiments do not carry sensitivities.
    threads:
        The threads of the thread pool of sbmlsim-core. Defaults to the
        number of CPUs. :class:`pypesto.engine.SbmlsimEngine` sets it for
        its processes; use ``1`` with a
        :class:`pypesto.engine.MultiProcessEngine` of one process per CPU.
    relative_tolerance, absolute_tolerance:
        The tolerances of the integrator. Default to the ones of the
        ``sbmlsim`` extension of the problem, else to the ones of
        sbmlsim-core.
    """

    def __init__(
        self,
        files: Mapping[str, bytes],
        yaml: str,
        x_ids: Sequence[str] | None = None,
        x_scales: Sequence[str] | None = None,
        x_names: Sequence[str] | None = None,
        jacobian: str | None = None,
        threads: int | None = None,
        relative_tolerance: float | None = None,
        absolute_tolerance: float | None = None,
    ):
        if sbmlsim_core is None:
            raise ImportError(
                "The `sbmlsim-core` package is required for the sbmlsim "
                "objective. Install it via `pip install pypesto[sbmlsim]` "
                "(Python 3.14 or newer)."
            )
        if jacobian is not None and jacobian not in JACOBIANS:
            raise ValueError(
                f"`jacobian` must be one of {JACOBIANS}, not {jacobian!r}."
            )
        self._files = dict(files)
        self._yaml = yaml
        self.jacobian = jacobian
        self.threads = threads
        self.relative_tolerance = relative_tolerance
        self.absolute_tolerance = absolute_tolerance
        # the jacobian the problem was built with, which copies reuse
        self._jacobian_of = jacobian
        self._build()

        if x_ids is None:
            x_ids = self.fit_problem.parameters
            if x_scales is None:
                x_scales = self.fit_problem.scales
        x_ids = [str(x_id) for x_id in x_ids]
        if x_scales is None:
            x_scales = [LIN] * len(x_ids)
        x_scales = [str(scale) for scale in x_scales]
        if len(x_scales) != len(x_ids):
            raise ValueError(
                f"`x_scales` has {len(x_scales)} entries for "
                f"{len(x_ids)} parameters."
            )
        if unknown := set(x_scales) - {LIN, LOG, LOG10}:
            raise ValueError(f"Unknown parameter scales: {sorted(unknown)}.")
        if missing := set(self.fit_problem.parameters) - set(x_ids):
            raise ValueError(
                "The parameters estimated by the PEtab problem are missing "
                f"from `x_ids`: {sorted(missing)}."
            )
        self.x_ids = x_ids
        self.x_scales = x_scales
        # the positions of the parameters of sbmlsim-core in the vector x
        self._index = np.array(
            [x_ids.index(x_id) for x_id in self.fit_problem.parameters],
            dtype=int,
        )
        self._scales_from = [x_scales[i] for i in self._index]
        self._scales_to = list(self.fit_problem.scales)
        self._same_scales = self._scales_from == self._scales_to

        super().__init__(x_names=x_ids if x_names is None else x_names)

    def _build(self) -> None:
        """Read and compile the problem in sbmlsim-core."""
        jacobian = self._jacobian_of or "sensitivities"
        self.sbmlsim_problem = sbmlsim_petab.Problem.from_files(
            self._files,
            self._yaml,
            relative_tolerance=self.relative_tolerance,
            absolute_tolerance=self.absolute_tolerance,
            # the forward sensitivities integrate the analytic df/dp
            parameter_jacobian=jacobian == "sensitivities",
        )
        try:
            self.fit_problem = self.sbmlsim_problem.fit_problem(
                threads=self.threads, jacobian=jacobian
            )
        except sbmlsim_core.SbmlsimCoreError as err:
            if self._jacobian_of is not None:
                raise
            logger.warning(
                "sbmlsim-core gives no forward sensitivities for this "
                "problem (%s); the derivatives are central differences.",
                err,
            )
            self.fit_problem = self.sbmlsim_problem.fit_problem(
                threads=self.threads, jacobian="central_differences"
            )
        if self.fit_problem.jacobian_of in JACOBIANS:
            self._jacobian_of = self.fit_problem.jacobian_of
        self.cost_offset = self.sbmlsim_problem.cost_offset

    @property
    def simulations_per_gradient(self) -> int:
        """Get the simulations of one evaluation of the gradient.

        One per experiment with forward sensitivities, one per experiment
        and parameter (plus one) with forward differences and two per
        experiment and parameter (plus one) with central differences.
        """
        n_simulations = self.sbmlsim_problem.n_simulations
        n_parameters = len(self.fit_problem.parameters)
        jacobian_of = self.fit_problem.jacobian_of
        if jacobian_of == "sensitivities":
            return n_simulations
        if jacobian_of == "central_differences":
            return n_simulations * (2 * n_parameters + 1)
        return n_simulations * (n_parameters + 1)

    #: Attributes holding the compiled problem, which copies share.
    _NATIVE = ("sbmlsim_problem", "fit_problem")

    def __deepcopy__(self, memo: dict | None = None) -> SbmlsimObjective:
        """Copy the objective, sharing the compiled problem.

        The evaluations of the compiled problem are thread-safe and do not
        change it, so copies run concurrently on it.
        """
        if memo is None:
            memo = {}
        other = self.__class__.__new__(self.__class__)
        memo[id(self)] = other
        for key, value in self.__dict__.items():
            other.__dict__[key] = (
                value if key in self._NATIVE else copy.deepcopy(value, memo)
            )
        return other

    def __getstate__(self) -> dict:
        """Pickle the objective without the compiled problem."""
        return {
            key: value
            for key, value in self.__dict__.items()
            if key not in self._NATIVE
        }

    def __setstate__(self, state: dict) -> None:
        """Unpickle the objective and compile its problem again."""
        self.__dict__.update(state)
        self._build()

    def get_config(self) -> dict:
        """Return basic information of the objective configuration."""
        info = super().get_config()
        info[X_NAMES] = self.x_names
        info["sbmlsim_core_version"] = sbmlsim_core.__version__
        info["jacobian"] = self.fit_problem.jacobian_of
        info["threads"] = self.fit_problem.threads
        info["relative_tolerance"] = self.relative_tolerance
        info["absolute_tolerance"] = self.absolute_tolerance
        return info

    def check_mode(self, mode: ModeType) -> bool:
        """See :class:`ObjectiveBase` documentation."""
        return mode in (MODE_FUN, MODE_RES)

    def check_sensi_orders(
        self,
        sensi_orders: tuple[int, ...],
        mode: ModeType,
    ) -> bool:
        """See :class:`ObjectiveBase` documentation.

        Second order in function mode is the Gauss-Newton approximation of
        the Hessian.
        """
        if not sensi_orders:
            return True
        max_order = 2 if mode == MODE_FUN else 1
        return max(sensi_orders) <= max_order

    def __call__(
        self,
        x: np.ndarray,
        sensi_orders: tuple[int, ...] = (0,),
        mode: ModeType = MODE_FUN,
        return_dict: bool = False,
        **kwargs,
    ) -> float | np.ndarray | tuple | dict[str, float | np.ndarray]:
        """See :class:`ObjectiveBase` documentation."""
        return super().__call__(x, sensi_orders, mode, return_dict, **kwargs)

    @property
    def estimated_indices(self) -> list[int]:
        """The positions of the parameters the PEtab problem estimates in x.

        In the order of the parameters of sbmlsim-core; every other entry of
        a parameter vector is fixed in the PEtab problem.
        """
        return self._index.tolist()

    def to_search(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map a parameter vector to the search space of sbmlsim-core.

        Parameters
        ----------
        x:
            The full parameter vector, on the scales ``x_scales``.

        Returns
        -------
        The point of the search space of sbmlsim-core, in the order of the
        estimated parameters of the PEtab problem, and the derivative of
        every one of its entries with respect to its entry of ``x``.
        """
        x = np.asarray(x, dtype=float)[self._index]
        if self._same_scales:
            return x, np.ones_like(x)
        z = np.empty_like(x)
        dz_dx = np.empty_like(x)
        for k, (value, scale_from, scale_to) in enumerate(
            zip(x, self._scales_from, self._scales_to, strict=True)
        ):
            p = _unscale(value, scale_from)
            z[k] = _scale(p, scale_to)
            dz_dx[k] = _dscale(p, scale_to) * _dunscale(value, scale_from)
        return z, dz_dx

    def from_search(self, z: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Map a point of the search space of sbmlsim-core to a parameter vector.

        The inverse of :meth:`to_search`.

        Parameters
        ----------
        z:
            The point of the search space of sbmlsim-core, in the order of
            the estimated parameters of the PEtab problem.
        x:
            The full parameter vector, on the scales ``x_scales``, whose
            entries which the PEtab problem does not estimate are kept.

        Returns
        -------
        The full parameter vector at ``z``, on the scales ``x_scales``.
        """
        out = np.array(x, dtype=float)
        for value, i, scale_from, scale_to in zip(
            np.asarray(z, dtype=float),
            self._index,
            self._scales_from,
            self._scales_to,
            strict=True,
        ):
            out[i] = _scale(_unscale(value, scale_to), scale_from)
        return out

    def parameter_values(self, x: np.ndarray) -> dict[str, float]:
        """Get the values of the estimated parameters on linear scale.

        Parameters
        ----------
        x:
            The full parameter vector, on the scales ``x_scales``.
        """
        x = np.asarray(x, dtype=float)
        return {
            x_id: _unscale(x[i], self.x_scales[i])
            for x_id, i in zip(
                self.fit_problem.parameters, self._index, strict=True
            )
        }

    def call_unprocessed(
        self,
        x: np.ndarray,
        sensi_orders: tuple[int, ...],
        mode: ModeType,
        return_dict: bool,
        **kwargs,
    ) -> dict:
        """
        Call objective function without pre- or post-processing and formatting.

        Returns
        -------
        result:
            A dict containing the results.
        """
        z, dz_dx = self.to_search(x)
        jacobian = any(order > 0 for order in sensi_orders)
        out = self.fit_problem.evaluate(z.tolist(), jacobian=jacobian)
        if out["failed"]:
            return self._failure(x.size, sensi_orders, mode)

        residuals = out["residuals"]
        ret: dict[str, Any] = {}
        if jacobian:
            sres_search = out["jacobian"] * dz_dx[np.newaxis, :]
            sres = np.zeros((residuals.size, x.size))
            sres[:, self._index] = sres_search

        if mode == MODE_RES:
            if 0 in sensi_orders:
                ret[RES] = residuals
            if 1 in sensi_orders:
                ret[SRES] = sres
            return ret

        if 0 in sensi_orders:
            ret[FVAL] = 0.5 * float(residuals @ residuals) - self.cost_offset
        if 1 in sensi_orders:
            ret[GRAD] = sres.T @ residuals
        if 2 in sensi_orders:
            ret[HESS] = sres.T @ sres
        return ret

    def fvals(self, xs: np.ndarray) -> np.ndarray:
        """Get the function values at many points, as one batch.

        The simulations of every point run in one call of sbmlsim-core,
        next to each other on its thread pool, which is how
        :class:`pypesto.sample.EmceeSampler` evaluates the proposals of its
        walkers. Unlike calls of the objective, the evaluations are not
        recorded in its history.

        Parameters
        ----------
        xs:
            The points, ``(n_points, dim)``, as the objective is called
            with them (the free parameters of the problem it was updated
            from, the full vectors otherwise).

        Returns
        -------
        The function values, ``inf`` where an integration failed.
        """
        xs = np.atleast_2d(np.asarray(xs, dtype=float))
        points = [
            self.to_search(self.pre_post_processor.preprocess(x=x))[0].tolist()
            for x in xs
        ]
        out = self.fit_problem.evaluate_many(points)
        residuals = out["residuals"]
        fvals = 0.5 * np.einsum("ij,ij->i", residuals, residuals)
        fvals -= self.cost_offset
        fvals[out["failed"]] = np.inf
        return fvals

    def _failure(
        self, dim: int, sensi_orders: tuple[int, ...], mode: ModeType
    ) -> dict:
        """Get the values of a failed evaluation: ``inf`` and ``nan``."""
        n_res = self.fit_problem.n_residuals
        ret = {}
        if mode == MODE_RES:
            if 0 in sensi_orders:
                ret[RES] = np.full(n_res, np.nan)
            if 1 in sensi_orders:
                ret[SRES] = np.full((n_res, dim), np.nan)
            return ret
        if 0 in sensi_orders:
            ret[FVAL] = np.inf
        if 1 in sensi_orders:
            ret[GRAD] = np.full(dim, np.nan)
        if 2 in sensi_orders:
            ret[HESS] = np.full((dim, dim), np.nan)
        return ret

    def simulate(
        self,
        x: np.ndarray,
        sensitivities: bool = False,
        simulation_table: bool = True,
    ) -> dict[str, Any]:
        """Simulate the PEtab problem at a parameter vector.

        Parameters
        ----------
        x:
            The full parameter vector, on the scales ``x_scales``.
        sensitivities:
            Whether to integrate the forward sensitivities of the
            experiments, for the derivatives of the simulated observables
            ``simulated_sensitivities``.
        simulation_table:
            Whether to include the PEtab simulation table.

        Returns
        -------
        The evaluation of sbmlsim-core: the log-likelihood ``llh``, ``chi2``,
        the simulated observables ``simulated``, the noise ``sigma`` and the
        log-likelihood ``log_likelihoods`` of every measurement, the PEtab
        simulation table as TSV (``simulation_table``) and the failed
        simulations (``failures``). With ``sensitivities``,
        ``simulated_sensitivities`` are the derivatives of ``simulated``
        with respect to every entry of ``x`` on its scale,
        ``(n_measurements, x.size)``, 0 for the entries which the PEtab
        problem does not estimate and ``nan`` in the rows of a failed
        simulation or one without sensitivities (algebraic rules, delays).
        """
        x = np.asarray(x, dtype=float)
        values = self.parameter_values(x)
        linear = [values[x_id] for x_id in self.fit_problem.parameters]
        evaluation = self.sbmlsim_problem.evaluate(
            linear,
            simulation_table=simulation_table,
            sensitivities=sensitivities,
        )
        if sensitivities:
            # the chain rule from the linear values to the scales of x
            factors = np.array(
                [
                    _derivative(value, self.x_scales[i])
                    for value, i in zip(linear, self._index, strict=True)
                ]
            )
            derivatives = evaluation["simulated_sensitivities"] * factors
            out = np.zeros((derivatives.shape[0], x.size))
            out[:, self._index] = derivatives
            evaluation["simulated_sensitivities"] = out
        return evaluation


def petab_files(
    petab_problem: v1.Problem | v2.Problem,
    priors: bool = False,
) -> tuple[dict[str, bytes], str]:
    """Get the files of a PEtab problem as sbmlsim-core reads them.

    sbmlsim-core reads PEtab v2. A PEtab v1 problem is converted to PEtab v2.

    Parameters
    ----------
    petab_problem:
        The PEtab v1 or v2 problem.
    priors:
        Whether to keep the priors of the parameter table. Without them, the
        objective of sbmlsim-core is the negative log-likelihood, and pyPESTO
        adds the priors as a separate term.

    Returns
    -------
    The contents of the files by their paths, and the path of the YAML file,
    the arguments ``files`` and ``yaml`` of :class:`SbmlsimObjective`.
    """
    import petab.v1
    from petab import v2

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        if isinstance(petab_problem, petab.v1.Problem):
            from petab.v2.petab1to2 import petab1to2

            yaml_v1 = petab_problem.to_files_generic(tmp / "v1")
            # the converted problem is read from the files it is written to;
            # the scales of v1 are the scales of pyPESTO, which the objective
            # maps to the search space of sbmlsim-core itself
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", "Parameter scales are not supported"
                )
                petab1to2(yaml_v1, tmp / "converted")
            (yaml_v2,) = (tmp / "converted").glob("*.yaml")
            petab_problem = v2.Problem.from_yaml(yaml_v2)
        elif not isinstance(petab_problem, v2.Problem):
            raise TypeError(
                "Expected a PEtab v1 or v2 problem, not "
                f"{type(petab_problem).__name__}."
            )
        else:
            petab_problem = copy.deepcopy(petab_problem)
        if not priors:
            for parameter in petab_problem.parameters:
                parameter.prior_distribution = None
                parameter.prior_parameters = []

        directory = tmp / "v2"
        petab_problem.to_files(directory)
        files = {
            path.relative_to(directory).as_posix(): path.read_bytes()
            for path in sorted(directory.rglob("*"))
            if path.is_file()
        }
    yamls = [name for name in files if name.endswith((".yaml", ".yml"))]
    if len(yamls) != 1:
        raise ValueError(
            f"Expected one YAML file of the PEtab problem, found {yamls}."
        )
    return files, yamls[0]


def _unscale(value: float, scale: str) -> float:
    """Get the linear value of a parameter on a scale."""
    if scale == LOG10:
        return 10.0**value
    if scale == LOG:
        return float(np.exp(value))
    return float(value)


def _derivative(value: float, scale: str) -> float:
    """Get the derivative of the linear value of a parameter on a scale."""
    if scale == LOG10:
        return float(value * np.log(10.0))
    if scale == LOG:
        return float(value)
    return 1.0


def _scale(value: float, scale: str) -> float:
    """Get the value of a parameter on a scale from its linear value."""
    if scale == LOG10:
        return float(np.log10(value))
    if scale == LOG:
        return float(np.log(value))
    return float(value)


def _dunscale(value: float, scale: str) -> float:
    """Get the derivative of the linear value with respect to the scaled."""
    if scale == LOG10:
        return 10.0**value * np.log(10.0)
    if scale == LOG:
        return float(np.exp(value))
    return 1.0


def _dscale(value: float, scale: str) -> float:
    """Get the derivative of the scaled value with respect to the linear."""
    if scale == LOG10:
        return 1.0 / (value * np.log(10.0))
    if scale == LOG:
        return 1.0 / value
    return 1.0
