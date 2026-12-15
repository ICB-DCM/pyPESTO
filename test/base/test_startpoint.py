"""Test the startpoint methods."""

import numpy as np
import pytest

import pypesto

from ..visualize import create_problem

# default setting
n_starts = 5
dim = 2
lb = -2 * np.ones(dim)
ub = 3 * np.ones(dim)

spmethods = [pypesto.startpoint.uniform, pypesto.startpoint.latin_hypercube]


@pytest.fixture(params=spmethods)
def spmethod(request):
    return request.param


def test_uniform():
    """Test startpoint generation using uniform sampling"""
    xs = pypesto.startpoint.uniform(n_starts=n_starts, lb=lb, ub=ub)
    assert xs.shape == (5, 2)
    assert np.all(xs >= lb)
    assert np.all(xs <= ub)


def test_latin_hypercube():
    """Test startpoint generation using lhs sampling"""
    xs = pypesto.startpoint.latin_hypercube(n_starts=n_starts, lb=lb, ub=ub)
    assert xs.shape == (5, 2)

    # test latin hypercube properties
    _lb = lb.reshape((1, -1))
    _ub = ub.reshape((1, -1))
    xs = (xs - _lb) / (_ub - _lb)
    xs *= n_starts

    for j_dim in range(0, dim):
        x = xs[:, j_dim]
        x = x.astype(int)
        assert np.array_equal(sorted(x), range(0, n_starts))


def test_unbounded_startpoints(spmethod):
    """Test Exceptions for non-finite lb/ub"""
    for lb_, ub_ in [
        (-np.inf * np.ones(lb.shape), ub),
        (lb, np.inf * np.ones(ub.shape)),
        (np.nan * np.ones(lb.shape), ub),
        (lb, np.nan * np.ones(ub.shape)),
    ]:
        with pytest.raises(ValueError):
            spmethod(n_starts=n_starts, lb=lb_, ub=ub_)


@pytest.mark.parametrize("check_fval", [True, False])
@pytest.mark.parametrize("check_grad", [True, False])
def test_resampling(check_fval: bool, check_grad: bool):
    """Test that startpoint resampling works."""
    dim = 3
    lb = -1 * np.ones(shape=dim)
    ub = 1 * np.ones(shape=dim)

    def fun(x: np.ndarray):
        if x[0] > 0.5:
            return np.nan
        if x[1] > 0.5:
            return np.inf
        if x[2] > 0.5:
            return -np.inf
        return np.sum(x)

    def grad(x: np.ndarray):
        if x[0] < -0.5:
            return np.full_like(x, fill_value=np.nan)
        if x[1] < -0.5:
            return np.full_like(x, fill_value=np.inf)
        if x[2] < -0.5:
            return np.full_like(x, fill_value=-np.inf)
        return x

    # startpoint guesses
    n_guesses = 20
    x_guesses = pypesto.startpoint.uniform(n_starts=n_guesses, lb=lb, ub=ub)

    # define objective and problem
    obj = pypesto.Objective(fun=fun, grad=grad)
    problem = pypesto.Problem(objective=obj, lb=lb, ub=ub, x_guesses=x_guesses)

    # define startpoint method (here only considering uniform for simplicity)
    startpoint_method = pypesto.startpoint.UniformStartpoints(
        use_guesses=True,
        check_fval=check_fval,
        check_grad=check_grad,
    )

    # find startpoints
    xs = startpoint_method(n_starts=40, problem=problem)

    # calculate function values and gradients
    fvals = np.array([fun(x) for x in xs])
    grads = np.array([grad(x) for x in xs])

    # check that function values are (not) finite
    if check_fval:
        assert np.isfinite(fvals).all()
    else:
        assert not np.isfinite(fvals).all()

    # check that gradients are (not) finite
    if check_grad:
        assert np.isfinite(grads).all()
    else:
        assert not np.isfinite(grads).all()

    # check that guesses were used and potentially discarded
    if check_fval or check_grad:
        assert not np.allclose(x_guesses, xs[:n_guesses, :])
    else:
        assert np.allclose(x_guesses, xs[:n_guesses, :])


def test_startpoints_from_problem():
    """Test that startpoints can be generated from a problem."""
    # create problem
    problem = create_problem()

    # generate startpoints
    xs = problem.get_startpoints(n_starts=n_starts)

    # check shape and bounds
    assert xs.shape == (n_starts, problem.dim)
    assert np.all(xs >= problem.lb)
    assert np.all(xs <= problem.ub)


def test_prior_startpoints_with_priors():
    """Test PriorStartpoints with full priors on all parameters."""
    from pypesto.objective import NegLogParameterPriors
    from pypesto.objective.priors import get_parameter_prior_dict
    from pypesto.startpoint import PriorStartpoints

    dim = 3
    lb = np.array([-2.0, -1.0, 0.0])
    ub = np.array([2.0, 3.0, 5.0])

    # Create priors for all parameters
    prior_list = [
        get_parameter_prior_dict(0, "normal", [0.0, 1.0], "lin"),
        get_parameter_prior_dict(1, "uniform", [-1.0, 3.0], "lin"),
        get_parameter_prior_dict(2, "normal", [2.0, 0.5], "lin"),
    ]
    priors = NegLogParameterPriors(prior_list)

    # Create objective and problem
    obj = pypesto.Objective(fun=lambda x: np.sum(x**2))
    problem = pypesto.Problem(
        objective=obj,
        lb=lb,
        ub=ub,
        x_priors_defs=priors,
    )

    # Create PriorStartpoints instance
    startpoint_method = PriorStartpoints(use_guesses=False)

    # Generate startpoints
    xs = startpoint_method(n_starts=50, problem=problem)

    # Check shape and bounds
    assert xs.shape == (50, dim)
    assert np.all(xs >= lb)
    assert np.all(xs <= ub)


def test_prior_startpoints_partial_priors():
    """Test PriorStartpoints with priors only on some parameters."""
    from pypesto.objective import NegLogParameterPriors
    from pypesto.objective.priors import get_parameter_prior_dict
    from pypesto.startpoint import PriorStartpoints

    dim = 4
    lb = np.array([-2.0, -1.0, 0.0, -3.0])
    ub = np.array([2.0, 3.0, 5.0, 1.0])

    # Create priors only for parameters 0 and 2 (not 1 and 3)
    prior_list = [
        get_parameter_prior_dict(0, "normal", [0.0, 1.0], "lin"),
        get_parameter_prior_dict(2, "normal", [2.0, 0.5], "lin"),
    ]
    priors = NegLogParameterPriors(prior_list)

    # Create objective and problem
    obj = pypesto.Objective(fun=lambda x: np.sum(x**2))
    problem = pypesto.Problem(
        objective=obj,
        lb=lb,
        ub=ub,
        x_priors_defs=priors,
    )

    # Create PriorStartpoints instance
    startpoint_method = PriorStartpoints(use_guesses=False)

    # Generate startpoints
    xs = startpoint_method(n_starts=50, problem=problem)

    # Check shape and bounds
    assert xs.shape == (50, dim)
    assert np.all(xs >= lb)
    assert np.all(xs <= ub)

    # Parameters without priors should be uniformly distributed
    # Check that parameters 1 and 3 vary across samples
    assert np.var(xs[:, 1]) > 0
    assert np.var(xs[:, 3]) > 0


def test_prior_startpoints_no_priors():
    """Test PriorStartpoints falls back to uniform when no priors available."""
    from pypesto.startpoint import PriorStartpoints

    dim = 2
    lb = -2 * np.ones(dim)
    ub = 3 * np.ones(dim)

    # Create objective and problem without priors
    obj = pypesto.Objective(fun=lambda x: np.sum(x**2))
    problem = pypesto.Problem(objective=obj, lb=lb, ub=ub)

    # Create PriorStartpoints instance
    startpoint_method = PriorStartpoints(use_guesses=False)

    # Generate startpoints
    xs = startpoint_method(n_starts=20, problem=problem)

    # Check shape and bounds
    assert xs.shape == (20, dim)
    assert np.all(xs >= lb)
    assert np.all(xs <= ub)


def _problem_with_priors_and_fixed_parameter(
    x_fixed_index: int, prior_indices: list[int]
) -> pypesto.Problem:
    """A problem with narrow normal priors at -5, 0, 5 and a fixed parameter."""
    from pypesto.objective import NegLogParameterPriors
    from pypesto.objective.priors import get_parameter_prior_dict

    means = [-5.0, 0.0, 5.0]
    priors = NegLogParameterPriors(
        [
            get_parameter_prior_dict(ix, "normal", [means[ix], 0.1], "lin")
            for ix in prior_indices
        ]
    )
    return pypesto.Problem(
        objective=pypesto.Objective(fun=lambda x: np.sum(x**2)),
        lb=-10 * np.ones(3),
        ub=10 * np.ones(3),
        x_priors_defs=priors,
        x_fixed_indices=[x_fixed_index],
        x_fixed_vals=[1.0],
    )


@pytest.mark.parametrize("x_fixed_index", [0, 1, 2])
def test_minimize_priors_fixed_parameters(x_fixed_index):
    """Multi-start optimization with priors and a fixed parameter."""
    import pypesto.optimize as optimize

    problem = _problem_with_priors_and_fixed_parameter(
        x_fixed_index, prior_indices=[0, 1, 2]
    )
    result = optimize.minimize(
        problem=problem,
        optimizer=optimize.ScipyOptimizer(options={"maxiter": 5}),
        n_starts=3,
        progress_bar=False,
    )
    assert len(result.optimize_result) == 3
    for x0 in result.optimize_result.x0:
        assert x0[x_fixed_index] == 1.0


@pytest.mark.parametrize(
    "x_fixed_index, prior_indices",
    [(0, [0, 1, 2]), (1, [0, 1, 2]), (2, [0, 1, 2]), (0, [0, 1]), (1, [2])],
)
def test_prior_startpoints_fixed_parameters(x_fixed_index, prior_indices):
    """The startpoints of the free parameters follow their priors."""
    from pypesto.startpoint import PriorStartpoints

    problem = _problem_with_priors_and_fixed_parameter(
        x_fixed_index, prior_indices
    )
    xs = PriorStartpoints(use_guesses=False)(n_starts=50, problem=problem)

    assert xs.shape == (50, 2)
    means = [-5.0, 0.0, 5.0]
    for col, ix in enumerate(problem.x_free_indices):
        if ix in prior_indices:
            assert abs(xs[:, col].mean() - means[ix]) < 0.2
            assert xs[:, col].std() < 0.2
        else:
            # uniform on [-10, 10]
            assert xs[:, col].std() > 1.0


def test_prior_startpoints_seed():
    """Prior startpoints are reproducible with `np.random.seed`."""
    from pypesto.startpoint import PriorStartpoints

    problem = _problem_with_priors_and_fixed_parameter(1, [0, 2])
    xs = []
    for _ in range(2):
        np.random.seed(0)
        xs.append(
            PriorStartpoints(use_guesses=False)(n_starts=5, problem=problem)
        )
    np.testing.assert_array_equal(xs[0], xs[1])
