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

try:
    from petab.v1 import scale, unscale
except ImportError:
    scale = unscale = None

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
    Every evaluation of this objective is a single batch of the engine, with
    the GIL released: the value, the gradient and the residuals of a point
    are read off the same simulations, and with ``threads`` greater than one
    the simulations of the experiments run in parallel.

    The objective is the negative log-likelihood of PEtab, as for
    :class:`pypesto.objective.AmiciObjective`. Priors of the parameter table
    are not part of it: :meth:`pypesto.petab.PetabImporter.create_problem`
    adds them as a separate prior term, which is why
    :func:`petab_files` removes them from the problem handed to sbmlsim-core.

    The objective provides function values, gradients and residuals with
    their sensitivities, and, for second order, the Gauss-Newton
    approximation of the Hessian (the Fisher information matrix of the
    residuals). By default, the derivatives come from the forward
    sensitivities of the experiments, accurate to the tolerances of the
    integrator, which sbmlsim-core carries across events, discontinuities
    (e.g. ``piecewise``) and steady states. It gives no sensitivities for
    experiments with algebraic rules or delays: the derivatives of such a
    problem are central differences, with a warning.

    Copies of the objective (:func:`copy.deepcopy`) share the compiled
    problem, whose evaluations are thread-safe. Pickling (for
    :class:`pypesto.engine.MultiProcessEngine`) compiles the problem again
    in the receiving process, with ``threads`` threads, from the disk cache
    of sbmlsim-core.

    Parameters
    ----------
    files:
        The contents of the files of a PEtab v2 problem, by their paths
        relative to the YAML file, e.g. from :func:`petab_files`.
    yaml:
        The path of the YAML file of the problem in ``files``.
    x_ids:
        The parameter IDs of the parameter vector the objective is called
        with. Every parameter that the PEtab problem estimates must be among
        them. Other entries must be parameters of the PEtab parameter table
        which the problem does not estimate (``estimate`` false). sbmlsim-core
        has no sensitivities for them and simulates them at their nominal
        values. The parameter vector must therefore hold these nominal
        values, or the objective raises a :class:`ValueError`. In a
        :class:`pypesto.Problem`, such parameters must stay fixed at their
        nominal values (see :meth:`update_from_problem`). To vary one of
        them, estimate it in the PEtab problem. Defaults to the estimated
        parameters of the PEtab problem.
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
        The number of threads of sbmlsim-core which run the simulations of
        the experiments of one evaluation in parallel. Defaults to ``1``.
        More threads pay off for a problem with many experiments, if the
        evaluations do not already run in parallel, e.g. in the processes of
        a :class:`pypesto.engine.MultiProcessEngine`.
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
        threads: int = 1,
        relative_tolerance: float | None = None,
        absolute_tolerance: float | None = None,
    ):
        if sbmlsim_core is None:
            raise ImportError(
                "The `sbmlsim-core` package is required for the sbmlsim "
                "objective. Install it via `pip install pypesto[sbmlsim]`."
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
        x_scales = [str(x_scale) for x_scale in x_scales]
        if len(x_scales) != len(x_ids):
            raise ValueError(
                f"`x_scales` has {len(x_scales)} entries for "
                f"{len(x_ids)} parameters."
            )
        if unknown := set(x_scales) - {LIN, LOG, LOG10}:
            raise ValueError(f"Unknown parameter scales: {sorted(unknown)}.")
        estimated = self.fit_problem.parameters
        if missing := set(estimated) - set(x_ids):
            raise ValueError(
                "The parameters estimated by the PEtab problem are missing "
                f"from `x_ids`: {sorted(missing)}."
            )
        self.x_ids = x_ids
        self.x_scales = x_scales
        # the positions of the parameters of sbmlsim-core in the vector x
        self._index = np.array(
            [x_ids.index(x_id) for x_id in estimated], dtype=int
        )
        # the positions of the parameters which the PEtab problem does not
        # estimate, and their nominal values on linear scale
        self._not_estimated_index = np.array(
            [i for i, x_id in enumerate(x_ids) if x_id not in estimated],
            dtype=int,
        )
        self._not_estimated_nominal = np.array([])
        if self._not_estimated_index.size:
            nominal = _nominal_values(self._files, self._yaml)
            not_estimated_ids = [x_ids[i] for i in self._not_estimated_index]
            if unknown := [
                x_id for x_id in not_estimated_ids if x_id not in nominal
            ]:
                raise ValueError(
                    "`x_ids` contains IDs which are not parameters of the "
                    f"PEtab problem: {unknown}."
                )
            self._not_estimated_nominal = np.array(
                [nominal[x_id] for x_id in not_estimated_ids], dtype=float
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
                threads=self.threads,
                jacobian=jacobian,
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
                threads=self.threads,
                jacobian="central_differences",
            )
        if self.fit_problem.jacobian_of in JACOBIANS:
            self._jacobian_of = self.fit_problem.jacobian_of
        self.cost_offset = self.sbmlsim_problem.cost_offset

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

    def update_from_problem(
        self,
        dim_full: int,
        x_free_indices: Sequence[int],
        x_fixed_indices: Sequence[int],
        x_fixed_vals: Sequence[float],
    ) -> None:
        """Handle fixed parameters.

        The parameters which the PEtab problem estimates can be fixed at any
        value, and unfixed again. The other parameters in ``x_ids`` must stay
        fixed at their nominal values: sbmlsim-core simulates them at these
        values and has no sensitivities for them. To vary one of them,
        estimate it in the PEtab problem.

        See :meth:`ObjectiveBase.update_from_problem` for the parameters.

        Raises
        ------
        ValueError:
            If a parameter which the PEtab problem does not estimate is free,
            or is fixed at a value other than its nominal value.
        """
        free_indices = set(x_free_indices)
        if free := [
            self.x_ids[i]
            for i in self._not_estimated_index
            if i in free_indices
        ]:
            raise ValueError(
                f"The parameters {free} are not estimated in the PEtab "
                "problem, so the sbmlsim objective cannot vary them and they "
                "cannot be unfixed. Estimate them in the PEtab problem "
                "instead."
            )
        x_full = np.full(dim_full, np.nan)
        x_full[list(x_fixed_indices)] = x_fixed_vals
        self._check_not_estimated(x_full)
        super().update_from_problem(
            dim_full=dim_full,
            x_free_indices=x_free_indices,
            x_fixed_indices=x_fixed_indices,
            x_fixed_vals=x_fixed_vals,
        )

    def _check_not_estimated(self, x: np.ndarray) -> None:
        """Check the parameters which the PEtab problem does not estimate.

        ``x`` must hold their nominal values, at which sbmlsim-core simulates
        them.
        """
        if not self._not_estimated_index.size:
            return
        values = np.array(
            [
                unscale(x[i], self.x_scales[i])
                for i in self._not_estimated_index
            ]
        )
        differ = ~np.isclose(
            values, self._not_estimated_nominal, rtol=1e-9, atol=0
        )
        if differ.any():
            details = ", ".join(
                f"{self.x_ids[i]} = {value:g} (nominal {nominal:g})"
                for i, value, nominal in zip(
                    self._not_estimated_index[differ],
                    values[differ],
                    self._not_estimated_nominal[differ],
                    strict=True,
                )
            )
            raise ValueError(
                "The sbmlsim objective simulates the parameters which the "
                "PEtab problem does not estimate at their nominal values, "
                f"but the parameter vector differs from them: {details}. "
                "Estimate these parameters in the PEtab problem, or change "
                "their nominal values there."
            )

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

    @property
    def estimated_indices(self) -> list[int]:
        """The positions of the parameters the PEtab problem estimates in x.

        In the order of the parameters of sbmlsim-core; every other entry of
        a parameter vector is fixed in the PEtab problem.
        """
        return self._index.tolist()

    def _to_search(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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
            p = unscale(value, scale_from)
            z[k] = scale(p, scale_to)
            dz_dx[k] = _dlinear(p, scale_from) / _dlinear(p, scale_to)
        return z, dz_dx

    def parameter_values(self, x: np.ndarray) -> dict[str, float]:
        """Get the values of the estimated parameters on linear scale.

        Parameters
        ----------
        x:
            The full parameter vector, on the scales ``x_scales``.

        Returns
        -------
        The values of every parameter the PEtab problem estimates, by their
        IDs.
        """
        x = np.asarray(x, dtype=float)
        return {
            x_id: float(unscale(x[i], self.x_scales[i]))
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
        self._check_not_estimated(x)
        z, dz_dx = self._to_search(x)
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
        r"""Simulate the PEtab problem at a parameter vector.

        Parameters
        ----------
        x:
            The full parameter vector, on the scales ``x_scales``.
        sensitivities:
            Whether to integrate the forward sensitivities of the
            experiments, for the derivatives of the simulated observables
            ``simulated_sensitivities``.
        simulation_table:
            Whether to include the simulation table of PEtab in the result,
            under the key ``simulation_table``. This table has the rows of
            the measurement table of the PEtab problem, with the column
            ``measurement`` replaced by the column ``simulation``, the
            simulated value of every measurement. It is a string of
            tab-separated values, which e.g.
            ``pandas.read_csv(io.StringIO(table), sep="\t")`` reads. Pass
            ``False`` to skip it if only the other entries are needed.

        Returns
        -------
        The evaluation of sbmlsim-core, a dict of:

        * ``llh``: the log-likelihood,
        * ``chi2``: the sum of the squared, noise-weighted residuals,
        * ``simulated``, ``sigma``, ``log_likelihoods``: the simulated
          value, the noise and the log-likelihood of every measurement, in
          the order of the measurement table,
        * ``simulation_table``: the simulation table, see above,
        * ``failures``: the simulations which failed, with their messages,
        * ``log_prior``, ``log_priors``, ``unnorm_log_posterior``: the
          log-prior and the unnormalized log-posterior of sbmlsim-core.
          :func:`petab_files` removes the priors of the PEtab problem, so
          these are not the priors which pyPESTO adds to the problem (see
          :class:`SbmlsimObjective`),
        * ``simulated_sensitivities``, with ``sensitivities`` only: the
          derivatives of ``simulated`` with respect to every entry of ``x``
          on its scale, ``(n_measurements, x.size)``, 0 for the entries
          which the PEtab problem does not estimate and ``nan`` in the rows
          of a failed simulation or one without sensitivities (algebraic
          rules, delays).
        """
        x = np.asarray(x, dtype=float)
        self._check_not_estimated(x)
        values = self.parameter_values(x)
        estimated = self.sbmlsim_problem.parameters
        evaluation = self.sbmlsim_problem.evaluate(
            [values[x_id] for x_id in estimated],
            simulation_table=simulation_table,
            sensitivities=sensitivities,
        )
        if sensitivities:
            # the chain rule from the linear values to the scales of x, for
            # the parameters of the objective
            columns = [
                (column, self.x_ids.index(x_id))
                for column, x_id in enumerate(estimated)
                if x_id in self.fit_problem.parameters
            ]
            derivatives = evaluation["simulated_sensitivities"]
            out = np.zeros((derivatives.shape[0], x.size))
            for column, i in columns:
                out[:, i] = derivatives[:, column] * _dlinear(
                    values[self.x_ids[i]], self.x_scales[i]
                )
            evaluation["simulated_sensitivities"] = out
        return evaluation


def petab_files(
    petab_problem: v1.Problem | v2.Problem,
) -> tuple[dict[str, bytes], str]:
    """Get the files of a PEtab problem as sbmlsim-core reads them.

    sbmlsim-core reads PEtab v2. A PEtab v1 problem is converted to PEtab v2.
    The priors of the parameter table are removed: the objective of
    sbmlsim-core is the negative log-likelihood, and pyPESTO adds the priors
    as a separate term.

    Parameters
    ----------
    petab_problem:
        The PEtab v1 or v2 problem.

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


def _nominal_values(files: Mapping[str, bytes], yaml: str) -> dict[str, float]:
    """Get the nominal values of the parameters of a PEtab v2 problem."""
    from petab import v2

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name, content in files.items():
            path = tmp / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        return v2.Problem.from_yaml(tmp / yaml).get_x_nominal_dict()


def _dlinear(value: float, x_scale: str) -> float:
    """Get the derivative of a linear value with respect to its scaled value.

    The derivative is given as a function of the linear ``value``. The
    derivative of a value on one scale with respect to its value on another
    is the quotient of the derivatives on the two scales.
    """
    if x_scale == LOG10:
        return value * np.log(10.0)
    if x_scale == LOG:
        return value
    return 1.0
