"""Test objective aggregation."""

import itertools as itt
from copy import deepcopy

import numpy as np
import pytest

import pypesto
from pypesto.C import MODE_FUN, MODE_RES
from pypesto.objective import NegLogParameterPriors
from pypesto.objective.priors import get_parameter_prior_dict

from ..util import load_amici_objective, poly_for_sensi, rosen_for_sensi

# absolute and relative test tolerance
ATOL = 1e-6
RTOL = 1e-4


def convreact_for_funmode(max_sensi_order, x=None):
    obj = load_amici_objective("conversion_reaction")[0]
    return {
        "obj": obj,
        "max_sensi_order": max_sensi_order,
        "x": x,
        "fval": obj.get_fval(x),
        "grad": obj.get_grad(x),
        "hess": obj.get_hess(x),
    }


def convreact_for_resmode(max_sensi_order, x=None):
    obj = load_amici_objective("conversion_reaction")[0]
    return {
        "obj": obj,
        "max_sensi_order": max_sensi_order,
        "x": x,
        "res": obj.get_res(x),
        "sres": obj.get_sres(x),
    }


def test_evaluate():
    """
    Test if values are computed correctly.
    """
    for struct in [
        rosen_for_sensi(2, False, [0, 1]),
        poly_for_sensi(2, True, [0.5]),
        convreact_for_funmode(2, [-0.3, -0.7]),
    ]:
        _test_evaluate_funmode(struct)
        _test_evaluate_prior(struct)

    resstruct = convreact_for_resmode(1, [-0.3, -0.7])
    _test_evaluate_resmode(resstruct)
    _test_evaluate_prior(resstruct)


def _test_evaluate_prior(struct):
    x = struct["x"]
    prior_list = [get_parameter_prior_dict(0, "normal", [0, 1], "lin")]
    obj = pypesto.objective.AggregatedObjective(
        [struct["obj"], NegLogParameterPriors(prior_list)]
    )
    for mode, max_sensi_order in zip(
        [MODE_RES, MODE_FUN], [1, 2], strict=True
    ):
        sensi_orders = range(max_sensi_order + 1)
        for num_orders in range(len(sensi_orders)):
            for sensi_order in itt.combinations(sensi_orders, num_orders):
                obj(x, sensi_order, mode=mode)


def _test_evaluate_funmode(struct):
    obj = pypesto.objective.AggregatedObjective([struct["obj"], struct["obj"]])
    x = struct["x"]
    fval_true = 2 * struct["fval"]
    grad_true = 2 * struct["grad"]
    hess_true = 2 * struct["hess"]
    max_sensi_order = struct["max_sensi_order"]

    # check function values
    if max_sensi_order >= 2:
        fval, grad, hess = obj(x, (0, 1, 2))
        assert np.isclose(fval, fval_true, atol=ATOL, rtol=RTOL)
        assert np.isclose(grad, grad_true, atol=ATOL, rtol=RTOL).all()
        assert np.isclose(hess, hess_true, atol=ATOL, rtol=RTOL).all()
    elif max_sensi_order >= 1:
        fval, grad = obj(x, (0, 1))
        assert np.isclose(fval, fval_true, atol=ATOL, rtol=RTOL)
        assert np.isclose(grad, grad_true, atol=ATOL, rtol=RTOL).all()

    # check default argument
    assert np.isclose(obj(x), fval_true, atol=ATOL, rtol=RTOL)

    # check convenience functions
    assert np.isclose(obj.get_fval(x), fval_true, atol=ATOL, rtol=RTOL)
    if max_sensi_order >= 1:
        assert np.isclose(
            obj.get_grad(x), grad_true, atol=ATOL, rtol=RTOL
        ).all()
    if max_sensi_order >= 2:
        assert np.isclose(
            obj.get_hess(x), hess_true, atol=ATOL, rtol=RTOL
        ).all()

    # check different calling types
    if max_sensi_order >= 1:
        grad = obj(x, (1,))
        assert np.isclose(grad, grad_true).all()

    if max_sensi_order >= 2:
        grad, hess = obj(x, (1, 2))
        assert np.isclose(grad, grad_true, atol=ATOL, rtol=RTOL).all()
        assert np.isclose(hess, hess_true, atol=ATOL, rtol=RTOL).all()

        hess = obj(x, (2,))
        assert np.isclose(hess, hess_true, atol=ATOL, rtol=RTOL).all()


def _test_evaluate_resmode(struct):
    obj = pypesto.objective.AggregatedObjective([struct["obj"], struct["obj"]])
    x = struct["x"]
    res_true = np.hstack([struct["res"], struct["res"]])
    sres_true = np.vstack([struct["sres"], struct["sres"]])
    max_sensi_order = struct["max_sensi_order"]

    # check function values
    if max_sensi_order >= 1:
        res, sres = obj(x, (0, 1), MODE_RES)
        assert np.isclose(res, res_true, atol=ATOL, rtol=RTOL).all()
        assert np.isclose(sres, sres_true, atol=ATOL, rtol=RTOL).all()

    res = obj(x, (0,), MODE_RES)
    assert np.isclose(res, res_true, atol=ATOL, rtol=RTOL).all()

    # check convenience functions)
    assert np.isclose(obj.get_res(x), res_true, atol=ATOL, rtol=RTOL).all()
    if max_sensi_order >= 1:
        assert np.isclose(
            obj.get_sres(x), sres_true, atol=ATOL, rtol=RTOL
        ).all()


def test_exceptions():
    with pytest.raises(TypeError):
        pypesto.objective.AggregatedObjective(
            rosen_for_sensi(2, False, [0, 1])["obj"]
        )
    with pytest.raises(TypeError):
        pypesto.objective.AggregatedObjective([0.5])

    with pytest.raises(ValueError):
        pypesto.objective.AggregatedObjective([])


def _squared_linear_residual(a, x_names=None) -> pypesto.Objective:
    """The objective (a @ x)^2, with its single residual a @ x."""
    a = np.asarray(a, dtype=float)
    return pypesto.Objective(
        fun=lambda x: (a @ x) ** 2,
        grad=lambda x: 2 * (a @ x) * a,
        hess=lambda x: 2 * np.outer(a, a),
        res=lambda x: np.array([a @ x]),
        sres=lambda x: a[np.newaxis, :],
        x_names=x_names,
    )


def test_x_indices():
    """Objectives on parameter subsets are mapped to the full vector."""
    # (x0 - x1)^2 + (x1 - 2 x2)^2 + x2^2, once from objectives on parameter
    #  subsets and once from objectives on all parameters
    x_names = ["x0", "x1", "x2"]
    aggregated = pypesto.objective.AggregatedObjective(
        [
            _squared_linear_residual([1, -1], x_names=["x0", "x1"]),
            _squared_linear_residual([1, -2]),
            _squared_linear_residual([0, 0, 1]),
        ],
        x_names=x_names,
        x_indices=[[0, 1], [1, 2], None],
    )
    full = pypesto.objective.AggregatedObjective(
        [
            _squared_linear_residual([1, -1, 0]),
            _squared_linear_residual([0, 1, -2]),
            _squared_linear_residual([0, 0, 1]),
        ]
    )

    x = np.array([1.0, 2.0, 4.0])
    for objective in (aggregated, deepcopy(aggregated)):
        for mode, sensi_orders in (
            (MODE_FUN, (0, 1, 2)),
            (MODE_RES, (0, 1)),
        ):
            for actual, expected in zip(
                objective(x, sensi_orders=sensi_orders, mode=mode),
                full(x, sensi_orders=sensi_orders, mode=mode),
                strict=True,
            ):
                assert np.allclose(actual, expected, rtol=RTOL, atol=ATOL)

    # copy after fixing a parameter: `x_indices` refer to all parameters
    aggregated.update_from_problem(
        dim_full=3,
        x_free_indices=[1, 2],
        x_fixed_indices=[0],
        x_fixed_vals=[1.0],
    )
    copied = deepcopy(aggregated)
    assert copied.x_names == aggregated.x_names == ["x1", "x2"]
    assert np.isclose(copied(x[1:]), aggregated(x[1:]))

    # invalid `x_indices`
    objectives = [_squared_linear_residual([1, -1], x_names=["x0", "x1"])]
    for kwargs, match in (
        ({"x_indices": [[0, 1]]}, "requires `x_names`"),
        ({"x_names": x_names, "x_indices": [[0, 1], None]}, "number of"),
        ({"x_names": x_names, "x_indices": [[0, 0]]}, "unique"),
        ({"x_names": x_names, "x_indices": [[0, 3]]}, "in \\[0, 3\\)"),
        ({"x_names": x_names, "x_indices": [[1, 0]]}, "the objective takes"),
    ):
        with pytest.raises(ValueError, match=match):
            pypesto.objective.AggregatedObjective(objectives, **kwargs)
