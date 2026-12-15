"""Tests for the batch evaluation of objectives, `ObjectiveBase.call_batch`."""

import numpy as np
import pytest

import pypesto
from pypesto.C import FVAL, GRAD, MODE_FUN, MODE_RES
from pypesto.history import HistoryOptions, MemoryHistory
from pypesto.objective import (
    AggregatedObjective,
    NegLogParameterPriors,
    NegLogPriors,
    Objective,
    get_parameter_prior_dict,
)

from ..util import BatchObjective, rosen_for_sensi

XS = np.array([[0.1, 0.2, -0.3], [1.0, -1.0, 0.5], [0.0, 2.0, 1.5]])


def normal_priors(dim: int) -> NegLogParameterPriors:
    """Normal priors on all of `dim` parameters."""
    return NegLogParameterPriors(
        [
            get_parameter_prior_dict(i, "normal", [0.5 * i, 2.0])
            for i in range(dim)
        ]
    )


def assert_results_equal(results, expected):
    """Check that two lists of results of `__call__` are equal."""
    assert len(results) == len(expected)
    for result, expected_result in zip(results, expected, strict=True):
        if isinstance(expected_result, dict):
            for key in (FVAL, GRAD):
                if key in expected_result:
                    np.testing.assert_array_equal(
                        result[key], expected_result[key]
                    )
        elif isinstance(expected_result, tuple):
            for value, expected_value in zip(
                result, expected_result, strict=True
            ):
                np.testing.assert_array_equal(value, expected_value)
        else:
            np.testing.assert_array_equal(result, expected_result)


@pytest.fixture(
    params=[
        "objective",
        "batch",
        "aggregated",
        "batch_with_priors",
        "x_indices",
    ]
)
def objective(request) -> pypesto.ObjectiveBase:
    if request.param == "objective":
        return rosen_for_sensi(max_sensi_order=2)["obj"]
    if request.param == "batch":
        return BatchObjective(mu=[0.0, 1.0, 2.0])
    if request.param == "aggregated":
        return AggregatedObjective(
            [rosen_for_sensi(max_sensi_order=2)["obj"]] * 2
        )
    if request.param == "batch_with_priors":
        return AggregatedObjective(
            [BatchObjective(mu=[0.0, 1.0, 2.0]), normal_priors(3)]
        )
    if request.param == "x_indices":
        # the likelihood takes the last two parameters only
        return AggregatedObjective(
            [BatchObjective(mu=[1.0, 2.0]), normal_priors(3)],
            x_names=["a", "b", "c"],
            x_indices=[[1, 2], None],
        )


@pytest.mark.parametrize("sensi_orders", [(0,), (1,), (0, 1)])
@pytest.mark.parametrize("return_dict", [False, True])
def test_call_batch_equals_pointwise(objective, sensi_orders, return_dict):
    """The batch gives the results of single calls."""
    results = objective.call_batch(
        XS, sensi_orders=sensi_orders, return_dict=return_dict
    )
    expected = [
        objective(x, sensi_orders=sensi_orders, return_dict=return_dict)
        for x in XS
    ]
    assert_results_equal(results, expected)


def test_call_batch_residuals():
    """The batch gives the results of single calls in residual mode."""
    objective = Objective(
        res=lambda x: np.asarray(x) - 1.0, sres=lambda x: np.eye(len(x))
    )
    results = objective.call_batch(XS, sensi_orders=(0, 1), mode=MODE_RES)
    expected = [objective(x, sensi_orders=(0, 1), mode=MODE_RES) for x in XS]
    assert_results_equal(results, expected)


def test_call_batch_history(objective):
    """Each point of a batch is recorded as a single call would be."""
    options = HistoryOptions(trace_record=True, trace_record_grad=True)
    objective.history = MemoryHistory(options=options)
    objective.call_batch(XS, sensi_orders=(0, 1))
    batch_history = objective.history

    objective.history = MemoryHistory(options=options)
    for x in XS:
        objective(x, sensi_orders=(0, 1))
    pointwise_history = objective.history

    assert batch_history.n_fval == pointwise_history.n_fval == len(XS)
    assert batch_history.n_grad == pointwise_history.n_grad == len(XS)
    np.testing.assert_array_equal(
        batch_history.get_x_trace(), pointwise_history.get_x_trace()
    )
    np.testing.assert_array_equal(
        batch_history.get_fval_trace(), pointwise_history.get_fval_trace()
    )
    np.testing.assert_array_equal(
        batch_history.get_grad_trace(), pointwise_history.get_grad_trace()
    )


def test_native_batch_is_one_call():
    """A native batch is evaluated with one call, also with priors."""
    likelihood = BatchObjective(mu=[0.0, 1.0, 2.0])
    objective = AggregatedObjective([likelihood, normal_priors(3)])
    objective.call_batch(XS)
    assert len(likelihood.counter.batches) == 1
    np.testing.assert_array_equal(likelihood.counter.batches[0], XS)
    assert likelihood.counter.n_single == 0


@pytest.mark.parametrize("with_priors", [False, True])
def test_call_batch_fixed_parameters(with_priors):
    """Fixed parameters are filled in and removed again, point by point."""
    likelihood = BatchObjective(mu=[0.0, 1.0, 2.0])
    objective = (
        AggregatedObjective([likelihood, normal_priors(3)])
        if with_priors
        else likelihood
    )
    problem = pypesto.Problem(
        objective=objective,
        lb=[-5] * 3,
        ub=[5] * 3,
        x_fixed_indices=[1],
        x_fixed_vals=[0.7],
    )
    xs = XS[:, [0, 2]]

    results = problem.objective.call_batch(xs, sensi_orders=(0, 1))
    expected = [problem.objective(x, sensi_orders=(0, 1)) for x in xs]
    assert_results_equal(results, expected)
    # gradients w.r.t. the free parameters
    assert all(grad.shape == (2,) for _, grad in results)

    # the objective gets the full parameter vectors, as one batch
    (batch,) = likelihood.counter.batches
    np.testing.assert_array_equal(batch[:, [0, 2]], xs)
    np.testing.assert_array_equal(batch[:, 1], 0.7)


def test_has_native_batch():
    """Only objectives that override the batch hook batch natively."""
    batch = BatchObjective(mu=[0.0, 1.0, 2.0])
    plain = rosen_for_sensi(max_sensi_order=2)["obj"]
    priors = normal_priors(3)

    assert batch.has_native_batch
    assert not plain.has_native_batch
    assert not priors.has_native_batch
    assert not NegLogPriors([priors]).has_native_batch
    # an aggregate batches natively if any of its objectives does
    assert AggregatedObjective([batch, priors]).has_native_batch
    assert not AggregatedObjective([plain, priors]).has_native_batch


def test_call_batch_respects_overrides():
    """A batch hook does not bypass a later point-wise override."""

    class ShiftedBatchObjective(BatchObjective):
        """Overrides `call_unprocessed`, but not the batch hook."""

        def call_unprocessed(self, x, sensi_orders, mode, return_dict, **kw):
            result = super().call_unprocessed(
                x, sensi_orders, mode, return_dict
            )
            result[FVAL] += 1.0
            return result

    shifted = ShiftedBatchObjective(mu=[0.0, 1.0, 2.0])
    assert not shifted.has_native_batch
    assert_results_equal(shifted.call_batch(XS), [shifted(x) for x in XS])
    assert not shifted.counter.batches

    class CallBatchObjective(BatchObjective):
        """Overrides `__call__`, but not `call_batch`."""

        def __call__(self, x, *args, **kwargs):
            return 42.0

    overridden = CallBatchObjective(mu=[0.0, 1.0, 2.0])
    assert not overridden.has_native_batch
    assert overridden.call_batch(XS) == [42.0] * len(XS)

    class ShiftedAggregatedObjective(AggregatedObjective):
        """Overrides `call_unprocessed`, but not the batch hook."""

        def call_unprocessed(self, x, sensi_orders, mode, return_dict, **kw):
            result = super().call_unprocessed(
                x, sensi_orders, mode, return_dict=return_dict
            )
            result[FVAL] += 1.0
            return result

    aggregated = ShiftedAggregatedObjective(
        [BatchObjective(mu=[0.0, 1.0, 2.0])]
    )
    assert not aggregated.has_native_batch
    assert_results_equal(
        aggregated.call_batch(XS), [aggregated(x) for x in XS]
    )


def test_call_batch_input():
    """An empty batch gives no results, a single vector is rejected."""
    objective = BatchObjective(mu=[0.0, 1.0, 2.0])
    assert objective.call_batch([]) == []
    assert objective.call_batch(np.empty((0, 3))) == []
    assert not objective.counter.batches
    with pytest.raises(ValueError, match="shape"):
        objective.call_batch(XS[0])
    with pytest.raises(ValueError, match="sensi_orders"):
        objective.call_batch(XS, sensi_orders=(2,))
    with pytest.raises(ValueError, match="mode"):
        objective.call_batch(XS, mode=MODE_RES)


def test_call_batch_wrong_number_of_results():
    """A batch hook must return one result per point."""

    class BrokenBatchObjective(BatchObjective):
        def call_unprocessed_batch(self, xs, *args, **kwargs):
            return super().call_unprocessed_batch(xs[1:], *args, **kwargs)

    with pytest.raises(ValueError, match="2 results for 3 points"):
        BrokenBatchObjective(mu=[0.0, 1.0, 2.0]).call_batch(XS)


def test_call_batch_legacy_call_unprocessed():
    """An objective without `return_dict` in `call_unprocessed` works."""

    class LegacyObjective(pypesto.ObjectiveBase):
        def check_sensi_orders(self, sensi_orders, mode):
            return mode == MODE_FUN and set(sensi_orders) <= {0}

        def call_unprocessed(self, x, sensi_orders, mode, **kwargs):
            return {FVAL: float(np.sum(x))}

    objective = LegacyObjective()
    with pytest.warns(DeprecationWarning, match="return_dict"):
        results = objective.call_batch(XS)
    np.testing.assert_array_equal(results, XS.sum(axis=1))
