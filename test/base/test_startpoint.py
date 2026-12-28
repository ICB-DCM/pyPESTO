"""Test the startpoint methods."""

import warnings

import numpy as np
import pytest

import pypesto
import pypesto.optimize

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


@pytest.mark.parametrize("n_starts,k", [(10, 3), (10, 10)])
def test_explicit_startpoints(n_starts: int, k: int):
    """Explicit `startpoints` come first, followed by `problem.x_guesses`,
    followed by sampled points."""
    dim = 2
    lb = -2 * np.ones(dim)
    ub = 3 * np.ones(dim)

    obj = pypesto.Objective(fun=lambda x: np.sum(x**2))
    x_guesses = np.array([[1.0, 1.0], [2.0, 2.0]])
    problem = pypesto.Problem(objective=obj, lb=lb, ub=ub, x_guesses=x_guesses)

    explicit = pypesto.startpoint.uniform(n_starts=k, lb=lb, ub=ub)
    startpoint_method = pypesto.startpoint.UniformStartpoints()

    xs = startpoint_method(
        n_starts=n_starts, problem=problem, startpoints=explicit
    )

    assert xs.shape == (n_starts, dim)
    assert np.array_equal(explicit, xs[:k])
    # surplus guesses are dropped
    n_guesses = min(len(x_guesses), n_starts - k)
    assert np.array_equal(x_guesses[:n_guesses], xs[k : k + n_guesses])


def test_explicit_startpoints_not_resampled_if_complete():
    """Explicit startpoints are returned unchanged if none are sampled,
    even if the startpoint method checks function values."""
    problem = pypesto.Problem(
        objective=pypesto.Objective(fun=lambda x: -np.sum(x)),
        lb=-np.ones(2),
        ub=np.ones(2),
    )
    # descending order of fval; would be reordered by `check_and_resample`
    explicit = np.array([[-0.5, -0.5], [0.0, 0.0], [0.5, 0.5]])
    xs = pypesto.startpoint.UniformStartpoints(check_fval=True)(
        n_starts=3, problem=problem, startpoints=explicit
    )
    assert np.array_equal(xs, explicit)


def test_explicit_startpoints_replaced_with_warning():
    """Explicit startpoints with non-finite function values are replaced
    with a warning if points are sampled and function values are checked."""
    problem = pypesto.Problem(
        objective=pypesto.Objective(
            fun=lambda x: np.inf if x[0] < -0.9 else np.sum(x**2)
        ),
        lb=-np.ones(2),
        ub=np.ones(2),
    )
    explicit = np.array([[0.5, 0.5], [-0.95, 0.0]])
    with pytest.warns(UserWarning, match=r"indices \[1\]"):
        xs = pypesto.startpoint.UniformStartpoints(check_fval=True)(
            n_starts=4, problem=problem, startpoints=explicit
        )
    assert xs.shape == (4, 2)
    assert np.all(xs[:, 0] >= -0.9)
    assert any(np.array_equal(x, explicit[0]) for x in xs)


def test_minimize_startpoints_with_max_n_starts(monkeypatch):
    """Startpoints are cut to the number of starts as bounded via
    `PYPESTO_MAX_N_STARTS`."""
    monkeypatch.setenv(pypesto.C.PYPESTO_MAX_N_STARTS, "2")
    problem = pypesto.Problem(
        objective=pypesto.Objective(fun=lambda x: np.sum(x**2)),
        lb=-np.ones(2),
        ub=np.ones(2),
    )
    startpoints = np.linspace(-0.5, 0.5, 10).reshape(5, 2)
    result = pypesto.optimize.minimize(
        problem,
        n_starts=5,
        startpoints=startpoints,
        optimizer=pypesto.optimize.ScipyOptimizer(options={"maxiter": 1}),
        progress_bar=False,
    )
    assert len(result.optimize_result) == 2
    x0s = sorted(tuple(r.x0) for r in result.optimize_result.list)
    assert x0s == sorted(tuple(x) for x in startpoints[:2])


@pytest.mark.parametrize(
    "startpoints,match",
    [
        (np.zeros(2), "shape"),
        (np.zeros((1, 3)), "shape"),
        (np.zeros((3, 2)), "only 2 starts"),
        (np.array([[np.nan, 0.0]]), "finite"),
    ],
)
def test_explicit_startpoints_invalid(startpoints, match):
    """Malformed explicit startpoints are rejected."""
    problem = pypesto.Problem(
        objective=pypesto.Objective(fun=lambda x: np.sum(x**2)),
        lb=-np.ones(2),
        ub=np.ones(2),
    )
    with pytest.raises(ValueError, match=match):
        pypesto.startpoint.UniformStartpoints()(
            n_starts=2, problem=problem, startpoints=startpoints
        )


@pytest.mark.parametrize("max_n_starts", [None, "1"])
def test_minimize_warnings_attributed_to_caller(max_n_starts, monkeypatch):
    """The bounds warning from `minimize` is emitted once and points at the
    caller, also if `PYPESTO_MAX_N_STARTS` reduces the number of starts."""
    if max_n_starts is not None:
        monkeypatch.setenv(pypesto.C.PYPESTO_MAX_N_STARTS, max_n_starts)
    problem = pypesto.Problem(
        objective=pypesto.Objective(fun=lambda x: np.sum(x**2)),
        lb=-np.ones(2),
        ub=np.ones(2),
    )
    optimizer = pypesto.optimize.ScipyOptimizer(options={"maxiter": 1})

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        pypesto.optimize.minimize(
            problem,
            n_starts=2,
            startpoints=[[5.0, 5.0]],
            optimizer=optimizer,
            progress_bar=False,
        )
    bounds_warnings = [w for w in record if "bounds" in str(w.message)]
    assert len(bounds_warnings) == 1
    assert bounds_warnings[0].filename == __file__


def test_explicit_startpoints_empty_and_out_of_bounds():
    """Empty explicit startpoints are allowed; out-of-bounds ones warn."""
    problem = pypesto.Problem(
        objective=pypesto.Objective(fun=lambda x: np.sum(x**2)),
        lb=-np.ones(2),
        ub=np.ones(2),
    )
    method = pypesto.startpoint.UniformStartpoints()
    xs = method(n_starts=2, problem=problem, startpoints=[])
    assert xs.shape == (2, 2)

    with pytest.warns(UserWarning, match="violate the bounds"):
        xs = method(n_starts=2, problem=problem, startpoints=[[2.0, 0.0]])
    assert np.array_equal(xs[0], [2.0, 0.0])


def test_minimize_validates_startpoints_for_custom_startpoint_method():
    """`minimize` passes validated startpoints to any startpoint method."""
    received = []

    class CustomStartpoints(pypesto.startpoint.StartpointMethod):
        def __call__(self, n_starts, problem, startpoints=None):
            received.append(startpoints)
            return np.vstack(
                [startpoints, np.zeros((n_starts - len(startpoints), 2))]
            )

    problem = pypesto.Problem(
        objective=pypesto.Objective(fun=lambda x: np.sum(x**2)),
        lb=-np.ones(2),
        ub=np.ones(2),
        startpoint_method=CustomStartpoints(),
    )
    optimizer = pypesto.optimize.ScipyOptimizer(options={"maxiter": 1})
    pypesto.optimize.minimize(
        problem,
        n_starts=2,
        startpoints=[[0.1, 0.2]],
        optimizer=optimizer,
        progress_bar=False,
    )
    assert isinstance(received[0], np.ndarray)
    np.testing.assert_array_equal(received[0], [[0.1, 0.2]])

    with pytest.raises(ValueError, match="only 2 starts"):
        pypesto.optimize.minimize(
            problem,
            n_starts=2,
            startpoints=np.zeros((3, 2)),
            optimizer=optimizer,
            progress_bar=False,
        )

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        pypesto.optimize.minimize(
            problem,
            n_starts=2,
            startpoints=[[5.0, 5.0]],
            optimizer=optimizer,
            progress_bar=False,
        )
    assert len([w for w in record if "bounds" in str(w.message)]) == 1


def test_minimize_custom_startpoint_method_without_startpoints_arg():
    """`minimize` supports custom startpoint methods that predate the
    `startpoints` argument, as long as no (or empty) startpoints are
    passed."""

    class LegacyStartpoints(pypesto.startpoint.StartpointMethod):
        def __call__(self, n_starts, problem):
            return np.full((n_starts, problem.dim), 0.5)

    problem = pypesto.Problem(
        objective=pypesto.Objective(fun=lambda x: np.sum(x**2)),
        lb=-np.ones(2),
        ub=np.ones(2),
        startpoint_method=LegacyStartpoints(),
    )
    for startpoints in (None, []):
        result = pypesto.optimize.minimize(
            problem=problem,
            optimizer=pypesto.optimize.ScipyOptimizer(),
            n_starts=2,
            startpoints=startpoints,
            progress_bar=False,
        )
        assert all(
            np.array_equal(r.x0, [0.5, 0.5])
            for r in result.optimize_result.list
        )


def test_no_startpoints_rejects_explicit_startpoints():
    """`NoStartpoints` must reject non-empty explicit `startpoints`."""
    problem = pypesto.Problem(
        objective=pypesto.Objective(fun=lambda x: np.sum(x**2)),
        lb=-np.ones(2),
        ub=np.ones(2),
    )
    with pytest.raises(ValueError):
        pypesto.startpoint.NoStartpoints()(
            n_starts=2, problem=problem, startpoints=np.zeros((1, 2))
        )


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


def test_prior_startpoints_resampling_uses_priors():
    """Test that points with non-finite fval are resampled from the priors."""
    from pypesto.objective import NegLogParameterPriors
    from pypesto.objective.priors import get_parameter_prior_dict
    from pypesto.startpoint import PriorStartpoints

    # narrow prior around 0 within wide bounds
    priors = NegLogParameterPriors(
        [get_parameter_prior_dict(0, "normal", [0.0, 0.1], "lin")]
    )
    # non-finite on half of the prior mass, so about half the points resample
    obj = pypesto.Objective(fun=lambda x: np.nan if x[0] > 0 else x[0] ** 2)
    problem = pypesto.Problem(
        objective=obj, lb=[-5.0], ub=[5.0], x_priors_defs=priors
    )

    xs = PriorStartpoints(use_guesses=False, check_fval=True)(
        n_starts=50, problem=problem
    )

    assert np.all(xs <= 0)
    # uniform resampling would put points far outside the prior mass
    assert np.all(xs > -1)


def test_resampling_fails_for_objective_nowhere_finite():
    """Test that resampling raises instead of looping forever."""
    problem = pypesto.Problem(
        objective=pypesto.Objective(fun=lambda x: np.nan), lb=[-1.0], ub=[1.0]
    )
    method = pypesto.startpoint.UniformStartpoints(
        check_fval=True, max_resamples=3
    )
    with pytest.raises(RuntimeError, match="after 3 resamples"):
        method(n_starts=1, problem=problem)
