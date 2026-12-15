"""Tests for AMICI objectives with and without a quadratic likelihood."""

import amici.sim.sundials as asd
import numpy as np
import pandas as pd
import petab.v1 as petab
import pytest
from petab.v1.models.sbml_model import SbmlModel

from pypesto.C import MODE_FUN, MODE_RES
from pypesto.petab import PetabImporter


def _petab_problem(laplace_measured: bool = False) -> petab.Problem:
    """A small PEtab problem with a normal and a Laplace observable."""
    model = SbmlModel.from_antimony(
        """
        model conversion
            species A = 1, B = 0, $C = 1; k1 = 0.5; k2 = 0.1
            r1: A => B; k1 * A * C
            r2: B => A; k2 * B
        end
        """
    )
    observable_df = pd.DataFrame(
        {
            petab.OBSERVABLE_ID: ["obs_normal", "obs_laplace"],
            petab.OBSERVABLE_FORMULA: ["A", "B"],
            petab.NOISE_DISTRIBUTION: [petab.NORMAL, petab.LAPLACE],
            petab.NOISE_FORMULA: ["0.2", "0.2"],
        }
    )
    time = np.array([1.0, 2, 4, 10])
    measured = ["obs_normal"] + (["obs_laplace"] if laplace_measured else [])
    measurement_df = pd.DataFrame(
        {
            petab.OBSERVABLE_ID: np.repeat(measured, len(time)),
            petab.SIMULATION_CONDITION_ID: "c0",
            petab.TIME: np.tile(time, len(measured)),
            petab.MEASUREMENT: 0.5,
        }
    )
    parameter_df = pd.DataFrame(
        {
            petab.PARAMETER_ID: ["k1", "k2"],
            petab.PARAMETER_SCALE: petab.LOG10,
            petab.LOWER_BOUND: 1e-3,
            petab.UPPER_BOUND: 1e1,
            petab.NOMINAL_VALUE: [0.5, 0.1],
            petab.ESTIMATE: 1,
        }
    )
    return petab.Problem(
        model=model,
        condition_df=petab.get_condition_df(
            pd.DataFrame({petab.CONDITION_ID: ["c0"]})
        ),
        observable_df=petab.get_observable_df(observable_df),
        measurement_df=petab.get_measurement_df(measurement_df),
        parameter_df=petab.get_parameter_df(parameter_df),
    )


@pytest.mark.parametrize("laplace_measured", [False, True])
def test_residuals_and_fim_require_quadratic_llh(laplace_measured, tmp_path):
    """Residuals and the FIM are only available for a quadratic llh.

    The model has a Laplace observable. Only if it is measured, the negative
    log-likelihood is not quadratic in the residuals.
    """
    petab_problem = _petab_problem(laplace_measured=laplace_measured)
    problem = PetabImporter(
        petab_problem,
        output_folder=tmp_path / "model",
        model_name="conversion",
    ).create_problem(verbose=False)
    objective = problem.objective
    x = np.asarray(petab_problem.x_nominal_free_scaled)
    # forward sensitivities, as required for the FIM
    assert (
        objective.amici_solver.get_sensitivity_method()
        == asd.SensitivityMethod.forward
    )
    assert objective.fim_for_hess

    # the likelihood and its gradient are always available, and the
    #  gradient is not trivially zero
    fval, grad = objective(x, sensi_orders=(0, 1), mode=MODE_FUN)
    assert np.isfinite(fval)
    assert np.all(np.isfinite(grad)) and np.all(grad != 0)

    quadratic = not laplace_measured
    assert objective.is_quadratic_llh() is quadratic
    assert objective.has_res is quadratic
    assert objective.has_sres is quadratic
    assert objective.has_hess is quadratic

    if quadratic:
        res, sres = objective(x, sensi_orders=(0, 1), mode=MODE_RES)
        # all observables and time points, zero if not measured
        assert res.shape == (8,) and np.count_nonzero(res) == 4
        assert sres.shape == (8, 2) and np.count_nonzero(sres) == 8
        hess = objective(x, sensi_orders=(2,), mode=MODE_FUN)
        assert np.all(np.isfinite(hess)) and np.any(hess != 0)
        return

    with pytest.raises(ValueError, match="cannot be called with mode"):
        objective(x, sensi_orders=(0,), mode=MODE_RES)
    with pytest.raises(ValueError, match="cannot be called with"):
        objective(x, sensi_orders=(2,), mode=MODE_FUN)
    # bypassing the checks, the missing results are not silently ignored
    for sensi_orders, mode, match in (
        ((0,), MODE_RES, "The residuals were not computed. AMICI only"),
        ((2,), MODE_FUN, "Fisher information matrix was not computed"),
    ):
        with pytest.raises(ValueError, match=match):
            objective.call_unprocessed(
                problem.get_full_vector(x),
                sensi_orders=sensi_orders,
                mode=mode,
            )
