"""Predictions of PEtab problems simulated by sbmlsim-core."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from ..C import (
    CSV,
    H5,
    MODE_FUN,
    OUTPUT,
    OUTPUT_IDS,
    OUTPUT_SENSI,
    OUTPUT_SIGMAY,
    OUTPUT_WEIGHT,
    PARAMETER_IDS,
    TIMEPOINTS,
    ModeType,
)
from ..result import PredictionResult
from ..util import get_condition_label

if TYPE_CHECKING:
    from ..objective.sbmlsim import SbmlsimObjective

#: The relative step of the central differences of the output sensitivities
#: of a problem whose experiments carry no forward sensitivities (algebraic
#: rules, delays), on the scale of the parameter vector: the truncation error
#: is of the order of its square, and the integration error of the tolerances
#: divided by it.
SENSITIVITY_STEP = 1e-3


class SbmlsimPredictor:
    """Predictions of the observables of a PEtab problem by sbmlsim-core.

    The counterpart of :class:`pypesto.predict.AmiciPredictor` for a
    :class:`pypesto.objective.sbmlsim.SbmlsimObjective`, e.g. for
    :meth:`pypesto.ensemble.Ensemble.predict`.

    One condition of the prediction is one experiment of the PEtab problem
    (one model and experiment of a problem of several models). Its timepoints
    are the times of the measurements of the experiment, and its outputs the
    observables of the problem. sbmlsim-core simulates an observable at the
    times it is measured, so an output at a time at which its observable is
    not measured in that experiment is ``nan``.

    The parameter vectors of the predictor are the ones of its objective:
    the free parameters of a :class:`pypesto.Problem` the objective belongs
    to, its ``x_names``. The output sensitivities are the forward
    sensitivities of the simulations, one evaluation of the problem whatever
    the number of parameters and exact to the tolerances of the integrator,
    with respect to the parameters on their scales; for a problem whose
    experiments carry none (algebraic rules, delays), central differences of
    the simulations, one pair of evaluations per parameter which the PEtab
    problem estimates. The ones of a parameter which the PEtab problem does
    not estimate are 0, as in the gradient of the objective.
    """

    def __init__(
        self,
        objective: SbmlsimObjective,
        output_ids: Sequence[str] | None = None,
        condition_ids: Sequence[str] | None = None,
    ):
        """
        Initialize the predictor.

        Parameters
        ----------
        objective:
            The objective whose PEtab problem is simulated.
        output_ids:
            The observables to predict, in this order. Defaults to all
            observables of the measurements of the problem.
        condition_ids:
            The identifiers of the conditions of the prediction. Default to
            the identifiers of the experiments.
        """
        self.objective = objective
        metadata = objective.sbmlsim_problem.simulation_metadata
        observables = list(metadata["observableId"])
        experiments = list(metadata["experimentId"])
        times = np.asarray(metadata["time"], dtype=float)
        models = list(metadata.get("modelId", [""] * len(observables)))
        several_models = "modelId" in metadata

        if output_ids is None:
            output_ids = list(dict.fromkeys(observables))
        output_ids = list(output_ids)
        if unknown := set(output_ids) - set(observables):
            raise ValueError(
                f"The PEtab problem measures no observable {sorted(unknown)}."
            )
        self.output_ids = output_ids
        column = {output_id: i for i, output_id in enumerate(output_ids)}

        # the experiments in the order of their first measurement, and for
        # every measurement of an output its row and column in the output of
        # its experiment
        keys = list(dict.fromkeys(zip(models, experiments, strict=True)))
        self._timepoints: list[np.ndarray] = []
        self._rows: list[np.ndarray] = []
        self._cells: list[tuple[np.ndarray, np.ndarray]] = []
        self._measurements: list[np.ndarray] = []
        for key in keys:
            of_experiment = np.array(
                [
                    k
                    for k, at in enumerate(
                        zip(models, experiments, strict=True)
                    )
                    if at == key
                ],
                dtype=int,
            )
            timepoints = np.unique(times[of_experiment])
            predicted = np.array(
                [k for k in of_experiment if observables[k] in column],
                dtype=int,
            )
            self._timepoints.append(timepoints)
            self._measurements.append(of_experiment)
            self._rows.append(predicted)
            self._cells.append(
                (
                    np.searchsorted(timepoints, times[predicted]),
                    np.array(
                        [column[observables[k]] for k in predicted], dtype=int
                    ),
                )
            )

        if condition_ids is None:
            condition_ids = [
                (
                    f"{model}/{experiment}"
                    if several_models
                    else experiment or get_condition_label(i)
                )
                for i, (model, experiment) in enumerate(keys)
            ]
        condition_ids = list(condition_ids)
        if len(condition_ids) != len(keys):
            raise ValueError(
                f"`condition_ids` has {len(condition_ids)} entries for "
                f"{len(keys)} experiments."
            )
        self.condition_ids = condition_ids

    @property
    def x_names(self) -> list[str]:
        """The names of the entries of a parameter vector of the predictor."""
        return list(self.objective.x_names)

    def __call__(
        self,
        x: np.ndarray,
        sensi_orders: tuple[int, ...] = (0,),
        mode: ModeType = MODE_FUN,
        output_file: str = "",
        output_format: str = CSV,
        include_llh_weights: bool = False,
        include_sigmay: bool = False,
    ) -> PredictionResult:
        """
        Simulate the PEtab problem at a parameter vector.

        Parameters
        ----------
        x:
            The parameter vector, on the scales of the objective, with the
            entries ``x_names``.
        sensi_orders:
            ``0`` for the outputs, ``1`` for their sensitivities.
        mode:
            Accepted for compatibility with
            :class:`pypesto.predict.AmiciPredictor`; the outputs are the
            same in both modes.
        output_file:
            Path to an output file.
        output_format:
            Either ``'csv'`` or ``'h5'``, the format of ``output_file``.
        include_llh_weights:
            Whether to include the log-likelihood of every experiment as its
            weight, for weighted means of ensembles.
        include_sigmay:
            Whether to include the noise of the outputs, for weighted means
            of ensembles.

        Returns
        -------
        The timepoints, the outputs and, if requested, the output
        sensitivities, weights and noise of every experiment.
        """
        if any(order not in (0, 1) for order in sensi_orders):
            raise ValueError(
                "The predictions of sbmlsim-core support the sensitivity "
                f"orders 0 and 1, not {tuple(sensi_orders)}."
            )
        x = np.asarray(x, dtype=float)
        # the parameter vector of the objective, the fixed parameters of a
        # problem included
        x_full = self.objective.pre_post_processor.preprocess(x)
        sensitivities = None
        if 1 in sensi_orders:
            evaluation, derivatives = self._sensitivities(x_full)
            columns = [
                self.objective.x_ids.index(name) for name in self.x_names
            ]
            sensitivities = derivatives[:, columns]
        else:
            evaluation = self.objective.simulate(
                x_full, simulation_table=False
            )
        simulated = evaluation["simulated"]

        conditions = []
        for i_cond, timepoints in enumerate(self._timepoints):
            rows = self._rows[i_cond]
            cells = self._cells[i_cond]
            shape = (timepoints.size, len(self.output_ids))
            result = {
                TIMEPOINTS: timepoints,
                OUTPUT_IDS: self.output_ids,
                PARAMETER_IDS: self.x_names,
            }
            if 0 in sensi_orders:
                result[OUTPUT] = self._scatter(simulated[rows], cells, shape)
            if sensitivities is not None:
                output_sensi = np.full(
                    (timepoints.size, x.size, len(self.output_ids)), np.nan
                )
                output_sensi[cells[0], :, cells[1]] = sensitivities[rows]
                result[OUTPUT_SENSI] = output_sensi
            if include_llh_weights:
                result[OUTPUT_WEIGHT] = float(
                    evaluation["log_likelihoods"][
                        self._measurements[i_cond]
                    ].sum()
                )
            if include_sigmay:
                result[OUTPUT_SIGMAY] = self._scatter(
                    evaluation["sigma"][rows], cells, shape
                )
            conditions.append(result)

        prediction = PredictionResult(
            conditions, condition_ids=self.condition_ids
        )
        if output_file:
            if output_format == CSV:
                prediction.write_to_csv(output_file=output_file)
            elif output_format == H5:
                prediction.write_to_h5(output_file=output_file)
            else:
                raise ValueError(
                    f"Call to unknown format {output_format} for "
                    f"output of pyPESTO prediction."
                )
        return prediction

    @staticmethod
    def _scatter(
        values: np.ndarray,
        cells: tuple[np.ndarray, np.ndarray],
        shape: tuple[int, int],
    ) -> np.ndarray:
        """Place the values of measurements in the cells of an output."""
        out = np.full(shape, np.nan)
        out[cells] = values
        return out

    def _sensitivities(self, x: np.ndarray) -> tuple[dict, np.ndarray]:
        """Get the evaluation and the derivatives of the simulated measurements.

        Returns
        -------
        The evaluation at ``x``, and the derivatives of the simulated
        measurements with respect to every entry of ``x``,
        ``(n_measurements, x.size)``, 0 for the entries which the PEtab
        problem does not estimate: the forward sensitivities, or the central
        differences where the experiments carry none.
        """
        evaluation = self.objective.simulate(
            x, sensitivities=True, simulation_table=False
        )
        if not evaluation["failures"]:
            return evaluation, evaluation["simulated_sensitivities"]
        plain = self.objective.simulate(x, simulation_table=False)
        if plain["failures"]:
            # the simulations fail at x: the outputs and their derivatives
            # are nan
            return plain, evaluation["simulated_sensitivities"]
        return plain, self._differences(x)

    def _differences(self, x: np.ndarray) -> np.ndarray:
        """Get the central differences of the simulated measurements."""
        n_measurements = self.objective.sbmlsim_problem.n_measurements
        out = np.zeros((n_measurements, x.size))
        for i in self.objective.estimated_indices:
            step = SENSITIVITY_STEP * max(abs(x[i]), 1.0)
            forward, backward = x.copy(), x.copy()
            forward[i] += step
            backward[i] -= step
            out[:, i] = (
                self.objective.simulate(forward, simulation_table=False)[
                    "simulated"
                ]
                - self.objective.simulate(backward, simulation_table=False)[
                    "simulated"
                ]
            ) / (2 * step)
        return out
