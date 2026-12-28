"""Tests for `pypesto.sample` methods."""

import importlib
import logging
import warnings

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import ks_2samp, kstest, norm

import pypesto
import pypesto.optimize as optimize
import pypesto.sample as sample
from pypesto.C import OBJECTIVE_NEGLOGLIKE, OBJECTIVE_NEGLOGPOST
from pypesto.objective import (
    AggregatedObjective,
    NegLogParameterPriors,
    Objective,
    get_parameter_prior_dict,
)

from ..util import BatchObjective
from .util import (
    LB_GAUSSIAN,
    N_CHAINS,
    N_SAMPLE_FEW,
    N_SAMPLE_MANY,
    N_SAMPLE_SOME,
    N_STARTS_FEW,
    N_STARTS_SOME,
    STATISTIC_TOL,
    UB_GAUSSIAN,
    X_NAMES,
    create_petab_problem,
    gaussian_llh,
    gaussian_mixture_problem,
    gaussian_nllh_grad,
    gaussian_nllh_hess,
    gaussian_problem,
    negative_log_posterior,
    negative_log_prior,
    rosenbrock_problem,
)


@pytest.fixture(
    params=[
        "Metropolis",
        "AdaptiveMetropolis",
        "ParallelTempering",
        "AdaptiveParallelTempering",
        "Pymc",
        "Emcee",
        "Dynesty",
    ]
)
def sampler(request):
    if request.param == "Metropolis":
        return sample.MetropolisSampler(
            options={
                "show_progress": False,
            },
        )
    elif request.param == "AdaptiveMetropolis":
        return sample.AdaptiveMetropolisSampler(
            options={
                "show_progress": False,
            },
        )
    elif request.param == "ParallelTempering":
        return sample.ParallelTemperingSampler(
            internal_sampler=sample.MetropolisSampler(),
            options={
                "show_progress": False,
            },
            betas=[1, 1e-2, 1e-4],
        )
    elif request.param == "AdaptiveParallelTempering":
        return sample.AdaptiveParallelTemperingSampler(
            internal_sampler=sample.AdaptiveMetropolisSampler(),
            options={
                "show_progress": False,
            },
            n_chains=N_CHAINS,
        )
    elif request.param == "Pymc":
        from pypesto.sample.pymc import PymcSampler

        return PymcSampler(tune=5, progressbar=False, chains=N_CHAINS)
    elif request.param == "Emcee":
        return sample.EmceeSampler(nwalkers=10)
    elif request.param == "Dynesty":
        return sample.DynestySampler(
            objective_type=OBJECTIVE_NEGLOGLIKE,
            run_args={"maxiter": N_SAMPLE_FEW},
        )


@pytest.fixture(params=["gaussian", "gaussian_mixture", "rosenbrock"])
def problem(request):
    if request.param == "gaussian":
        return gaussian_problem()
    if request.param == "gaussian_mixture":
        return gaussian_mixture_problem()
    elif request.param == "rosenbrock":
        return rosenbrock_problem()


def test_pipeline(sampler, problem):
    """Check that a typical pipeline runs through."""
    # optimization
    optimizer = optimize.ScipyOptimizer(options={"maxiter": 10})
    result = optimize.minimize(
        problem=problem,
        n_starts=N_STARTS_FEW,
        optimizer=optimizer,
        progress_bar=False,
    )

    # sample
    result = sample.sample(
        problem=problem,
        sampler=sampler,
        n_samples=N_SAMPLE_FEW,
        result=result,
    )
    # test dynesty mcmc samples
    if isinstance(sampler, sample.DynestySampler):
        trace_original = sampler.get_original_samples().trace_neglogpost
        trace_mcmc = result.sample_result.trace_neglogpost
        # Nested sampling function values are monotonically increasing
        assert (np.diff(trace_original) <= 0).all()
        # MCMC samples are not
        assert not (np.diff(trace_mcmc) <= 0).all()
    # geweke test
    sample.geweke_test(result=result)


def test_ground_truth():
    """Test whether we actually retrieve correct distributions."""
    # use best self-implemented sampler, which has a chance of correctly
    # sample from the distribution
    sampler = sample.AdaptiveParallelTemperingSampler(
        internal_sampler=sample.AdaptiveMetropolisSampler(),
        options={
            "show_progress": False,
        },
        n_chains=N_CHAINS,
    )

    problem = gaussian_problem()

    result = optimize.minimize(
        problem,
        progress_bar=False,
        n_starts=N_STARTS_SOME,
    )

    result = sample.sample(
        problem,
        n_samples=N_SAMPLE_MANY,
        result=result,
        sampler=sampler,
    )

    # get samples of first chain
    samples = result.sample_result.trace_x[0].flatten()

    # test against different distributions

    statistic, pval = kstest(samples, "norm")
    assert statistic < STATISTIC_TOL

    statistic, pval = kstest(samples, "uniform")
    assert statistic > STATISTIC_TOL


def test_multiple_startpoints():
    problem = gaussian_problem()
    x0s = [np.array([0]), np.array([1]), np.array([2])]
    sampler = sample.ParallelTemperingSampler(
        internal_sampler=sample.MetropolisSampler(),
        options={
            "show_progress": False,
        },
        n_chains=N_CHAINS,
    )
    result = sample.sample(
        problem,
        n_samples=N_SAMPLE_FEW,
        x0=x0s,
        sampler=sampler,
    )

    assert result.sample_result.trace_neglogpost.shape[0] == N_CHAINS
    assert [
        result.sample_result.trace_x[0][0],
        result.sample_result.trace_x[1][0],
        result.sample_result.trace_x[2][0],
    ] == x0s


@pytest.mark.parametrize(
    "x0",
    [
        np.array([[0.1, 0.2], [-0.1, 0.3], [0.2, -0.2]]),  # 2D array
        [np.array([0.1, 0.2]), np.array([-0.1, 0.3])],  # list of 1D arrays
        np.array([[0.1, 0.2]]),  # single row
        np.array([0.1, 0.2]),  # single 1D vector
        None,  # nothing given
    ],
    ids=["2d-array", "list", "single-row", "1d", "none"],
)
def test_emcee_x0_shapes(x0):
    """Regression test for #1848: EmceeSampler accepts all x0 shapes."""
    pytest.importorskip("emcee")
    problem = pypesto.Problem(
        objective=pypesto.Objective(fun=lambda x: 0.5 * float(np.sum(x**2))),
        lb=-5 * np.ones(2),
        ub=5 * np.ones(2),
    )
    nwalkers = 6
    sampler = sample.EmceeSampler(nwalkers=nwalkers)
    sampler.initialize(problem, x0)

    assert np.all(sampler.state >= problem.lb)
    assert np.all(sampler.state <= problem.ub)
    # the guesses of the problem are restored
    assert problem.x_guesses_full.shape[0] == 0

    # the given vectors are used as walker starting positions
    if x0 is not None:
        given = np.atleast_2d(np.asarray(x0))
        for x in given:
            assert any(np.allclose(x, w) for w in sampler.state)

    sampler.sample(N_SAMPLE_FEW)
    trace_x = sampler.get_samples().trace_x
    assert trace_x.shape == (1, nwalkers * N_SAMPLE_FEW, 2)


def test_emcee_x0_3d_raises():
    """An x0 with too many dimensions is rejected."""
    pytest.importorskip("emcee")
    sampler = sample.EmceeSampler(nwalkers=6)
    with pytest.raises(ValueError, match="x0 must be"):
        sampler.initialize(gaussian_problem(), np.zeros((2, 2, 2)))


def test_regularize_covariance():
    """
    Make sure that `regularize_covariance` renders symmetric matrices
    positive definite.
    """
    matrix = np.array([[-1.0, -4.0], [-4.0, 1.0]])
    assert np.any(np.linalg.eigvals(matrix) < 0)
    reg = sample.adaptive_metropolis.regularize_covariance(matrix, 1e-6)
    assert np.all(np.linalg.eigvals(reg) >= 0)


# `pypesto.sample.geweke_test` is shadowed by the function of the same name,
# so `import pypesto.sample.geweke_test as geweke` would give the function.
geweke = importlib.import_module("pypesto.sample.geweke_test")


def _ar1(n: int, rho: float, rng: np.random.Generator, mean: float = 5.0):
    """Stationary AR(1) chain with unit marginal variance, shape (n, 1)."""
    noise = rng.normal(size=n) * np.sqrt(1 - rho**2)
    x = np.empty(n)
    x[0] = rng.normal()
    for t in range(1, n):
        x[t] = rho * x[t - 1] + noise[t]
    return (x + mean)[:, np.newaxis]


def test_geweke_spectrum0_estimates_long_run_variance():
    """Centered, sqrt(n)-batch estimate of S(0) converges (S(0) = 1)."""
    rng = np.random.default_rng(0)
    estimates = [
        geweke.spectrum0(rng.normal(5, 1, (10_000, 1))).item()
        for _ in range(200)
    ]
    assert abs(np.mean(estimates) - 1) < 0.05
    assert np.std(estimates) < 0.15


def test_geweke_zscore_invariant_to_shift_and_scale():
    """z must not depend on where the parameter sits or on its units."""
    chain = _ar1(1000, 0.5, np.random.default_rng(1))
    z, _ = geweke.calculate_zscore(chain)
    assert np.allclose(geweke.calculate_zscore(chain + 1000)[0], z)
    assert np.allclose(geweke.calculate_zscore(chain * 37)[0], z)


def test_geweke_zscore_segments():
    """The first floor(a*n) and the last floor(b*n) samples are compared.

    Both segments have mean 0.01 only if they are exactly [0, 100) and
    [500, 1000): any off-by-one picks up a 7 or drops the 1 or the 5.
    """
    chain = np.zeros((1000, 1))
    chain[100:500] = 7
    chain[99] = 1
    chain[500] = 5
    z, _ = geweke.calculate_zscore(chain, a=0.1, b=0.5)
    assert z.item() == 0


@pytest.mark.parametrize(
    "a, b, valid",
    [(0.5, 0.5, True), (0.4, 0.6, True), (0.6, 0.5, False), (0, 0.5, False)]
    + [(0.1, 1.2, False)],
)
def test_geweke_zscore_fraction_validation(a, b, valid):
    """Fractions must lie in (0, 1) and must not overlap."""
    chain = np.random.default_rng(2).normal(size=(100, 1))
    if valid:
        geweke.calculate_zscore(chain, a=a, b=b)
    else:
        with pytest.raises(ValueError):
            geweke.calculate_zscore(chain, a=a, b=b)


def test_geweke_zscore_degenerate_segments():
    """Constant segments give z = 0 (equal) or +-inf (different)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        equal, _ = geweke.calculate_zscore(np.ones((100, 1)))
        different, _ = geweke.calculate_zscore(
            np.r_[np.zeros(50), np.ones(50)][:, np.newaxis]
        )
    assert equal.item() == 0
    assert different.item() == -np.inf


def test_geweke_spectrum0_not_inflated_by_drift():
    """Centering each Geweke window, not the whole chain, keeps S(0) small."""
    rng = np.random.default_rng(3)
    chain = 5 + 0.003 * np.arange(1000)[:, np.newaxis]
    chain += rng.normal(size=(1000, 1))
    assert geweke.spectrum0(chain[:100]).item() < 2


@pytest.mark.parametrize(
    "max_abs_z, expected",
    [
        ([0.1] * 20, 0),  # nothing significant
        ([10, 10] + [0.1] * 18, 2),  # first two starting points rejected
        ([10] * 20, None),  # everything rejected
        ([3.06] + [0.0] * 19, 1),  # just above Holm's 1st threshold (3.05)
        ([3.04] + [0.0] * 19, 0),  # just below it
        ([5, 2.1, 2.2], 1),  # step-down stops at 2.2, so 2.1 is retained
        ([3, 1, 2], 1),  # case the previous rank mix-up got wrong
    ],
)
def test_geweke_holm_step_down(max_abs_z, expected):
    """Holm's procedure on the per-fragment p-values."""
    p_values = 2 * norm.sf(np.array(max_abs_z, dtype=float))
    assert geweke._first_not_rejected(p_values, 2.0) == expected


def test_geweke_combine_parameters():
    """Bonferroni over parameters: npar * smallest p, capped at 1."""
    p = np.array([[0.01, 0.5, 0.2], [0.9, 0.8, 0.7], [np.nan, 0.5, 0.5]])
    assert np.allclose(geweke._combine_parameters(p), [0.03, 1.0, 0.0])


def test_geweke_burn_in_iid():
    """A stationary chain has no burn-in."""
    chain = np.random.default_rng(4).normal(5, 1, (1000, 2))
    assert sample.diagnostics.burn_in_by_sequential_geweke(chain) == 0


def test_geweke_burn_in_transient():
    """A decaying initial transient (gone by ~250) is detected."""
    rng = np.random.default_rng(5)
    chain = 5 + rng.normal(size=(1000, 1))
    chain[:300] += 6 * np.exp(-np.arange(300) / 50)[:, np.newaxis]
    burn_in = sample.diagnostics.burn_in_by_sequential_geweke(chain)
    assert 50 <= burn_in <= 250


def test_geweke_burn_in_start_points():
    """The burn-in is one of the 20 start points floor(i * n / 20).

    With n = 1019, the old rule (multiples of n // 20 = 50) gives other
    start points from i = 2 on.
    """
    n = 1019
    rng = np.random.default_rng(5)
    chain = 5 + rng.normal(size=(n, 1))
    chain[:300] += 6 * np.exp(-np.arange(300) / 50)[:, np.newaxis]
    burn_in = sample.diagnostics.burn_in_by_sequential_geweke(chain)
    assert burn_in in np.arange(20) * n // 20
    assert 100 <= burn_in <= 254


def test_geweke_spectrum_deprecated():
    """`spectrum` warns that it will be removed."""
    with pytest.warns(DeprecationWarning, match="next meso release"):
        geweke.spectrum(np.random.default_rng(9).normal(size=100))


def test_geweke_burn_in_drift():
    """A drifting chain gets a large burn-in."""
    rng = np.random.default_rng(6)
    chain = 5 + 0.003 * np.arange(1000)[:, np.newaxis]
    chain += rng.normal(size=(1000, 1))
    assert sample.diagnostics.burn_in_by_sequential_geweke(chain) >= 500


@pytest.mark.parametrize("npar", [1, 10])
def test_geweke_burn_in_false_alarm_rate(npar):
    """Stationary chains rarely get a burn-in (family-wise level ~0.05).

    With 10 parameters, this needs the p-values combined over parameters
    (the largest |z| alone gives ~15% false alarms).
    """
    rng = np.random.default_rng(8)
    burn_ins = [
        sample.diagnostics.burn_in_by_sequential_geweke(
            np.hstack([_ar1(500, 0.3, rng) for _ in range(npar)])
        )
        for _ in range(100)
    ]
    assert np.mean(np.array(burn_ins) > 0) <= 0.12


@pytest.mark.parametrize("n", [1, 10, 19])
def test_geweke_burn_in_short_chain(n, caplog):
    """Chains shorter than the number of fragments are 'not converged'."""
    chain = np.random.default_rng(n).normal(size=(n, 2))
    with caplog.at_level(logging.WARNING):
        assert sample.diagnostics.burn_in_by_sequential_geweke(chain) == n
    assert "not have converged" in caplog.text


def test_geweke_test_unconverged():
    """Check that the geweke test reacts nicely to small sample numbers."""
    problem = gaussian_problem()

    sampler = sample.MetropolisSampler(
        options={
            "show_progress": False,
        },
    )

    # optimization
    result = optimize.minimize(
        problem=problem,
        n_starts=N_STARTS_FEW,
        progress_bar=False,
    )

    # sample
    result = sample.sample(
        problem,
        sampler=sampler,
        n_samples=N_SAMPLE_FEW,
        result=result,
    )

    # run geweke test (should not fail!)
    sample.geweke_test(result)


def test_autocorrelation_pipeline():
    """Check that the autocorrelation test works."""
    problem = gaussian_problem()

    sampler = sample.MetropolisSampler(
        options={
            "show_progress": False,
        },
    )

    # optimization
    result = optimize.minimize(
        problem=problem,
        n_starts=N_STARTS_FEW,
        progress_bar=False,
    )

    # sample
    result = sample.sample(
        problem=problem,
        sampler=sampler,
        n_samples=N_SAMPLE_SOME,
        result=result,
    )

    # run auto-correlation with previous geweke
    sample.geweke_test(result)

    ac1 = sample.auto_correlation(result)

    # run auto-correlation without previous geweke
    result.sample_result.burn_in = None
    ac2 = sample.auto_correlation(result)

    assert ac1 == ac2

    # run effective sample size with previous geweke
    # and autocorrelation
    ess1 = sample.effective_sample_size(result)

    # run effective sample size without previous geweke
    # and autocorrelation
    result.sample_result.burn_in = None
    result.sample_result.auto_correlation = None
    ess2 = sample.effective_sample_size(result)

    assert ess1 == ess2


def test_autocorrelation_short_chain():
    """Check that the autocorrelation
    reacts nicely to small sample numbers."""
    problem = gaussian_problem()

    sampler = sample.MetropolisSampler(
        options={
            "show_progress": False,
        },
    )

    # optimization
    result = optimize.minimize(
        problem=problem,
        n_starts=N_STARTS_FEW,
        progress_bar=False,
    )

    # sample
    result = sample.sample(
        problem,
        sampler=sampler,
        n_samples=N_SAMPLE_FEW,
        result=result,
    )

    # manually set burn in to chain length (only for testing!!)
    chain_length = result.sample_result.trace_x.shape[1]
    result.sample_result.burn_in = chain_length

    # run auto-correlation
    ac = sample.auto_correlation(result)

    assert ac is None

    # run effective sample size
    ess = sample.effective_sample_size(result)

    assert ess is None


@pytest.mark.flaky(reruns=3)
def test_autocorrelation_mixture():
    """Check that the autocorrelation is the same for the same chain
    with different scalings."""
    chain = np.array(np.random.randn(101, 2))

    auto_correlation_1 = sample.diagnostics.autocorrelation_sokal(chain=chain)
    auto_correlation_2 = sample.diagnostics.autocorrelation_sokal(
        chain=2 * chain
    )
    auto_correlation_3 = sample.diagnostics.autocorrelation_sokal(
        chain=-3 * chain
    )

    assert (abs(auto_correlation_1 - auto_correlation_2) < 1e-15).all()
    assert (abs(auto_correlation_2 - auto_correlation_3) < 1e-15).all()
    assert (abs(auto_correlation_1 - auto_correlation_3) < 1e-15).all()


def test_autocorrelation_dim():
    """Check that the autocorrelation returns as
    many entries as parameters."""
    # Loop over different sizes of parameter vectors
    for n in range(4):
        # create the chain for n parameters
        chain = np.array(np.random.randn(101, n + 1))
        # calculate the autocorrelation
        auto_correlation = sample.diagnostics.autocorrelation_sokal(
            chain=chain
        )
        assert len(auto_correlation) == (n + 1)


def test_autocorrelation_high():
    """Check that the autocorrelation is high for a not well-mixed chain."""
    # there should be always need to be some variability
    chain = np.concatenate(
        (np.ones((50, 1)), 2 * np.ones((35, 1)), np.ones((25, 1)))
    )

    auto_correlation = sample.diagnostics.autocorrelation_sokal(chain=chain)

    assert auto_correlation > 10


def test_empty_prior():
    """Check that priors are zero when none are defined."""
    # define negative log posterior
    posterior_fun = pypesto.Objective(fun=negative_log_posterior)

    # define pypesto problem without prior object
    test_problem = pypesto.Problem(
        objective=posterior_fun, lb=-10, ub=10, x_names=["x"]
    )

    sampler = sample.AdaptiveMetropolisSampler(
        options={
            "show_progress": False,
        },
    )

    result = sample.sample(
        test_problem,
        n_samples=N_SAMPLE_FEW,
        sampler=sampler,
        x0=np.array([0.0]),
    )

    # get log prior values of first chain
    logprior_trace = -result.sample_result.trace_neglogprior[0, :]

    # check that all entries are zero
    assert (logprior_trace == 0.0).all()


@pytest.mark.flaky(reruns=2)
def test_prior():
    """Check that priors are defined for sampling."""
    # define negative log posterior
    posterior_fun = pypesto.Objective(fun=negative_log_posterior)

    # define negative log prior
    prior_fun = pypesto.Objective(fun=negative_log_prior)

    # define pypesto prior object
    prior_object = pypesto.NegLogPriors(objectives=[prior_fun])

    # define pypesto problem using prior object
    test_problem = pypesto.Problem(
        objective=posterior_fun,
        x_priors_defs=prior_object,
        lb=LB_GAUSSIAN,
        ub=UB_GAUSSIAN,
        x_names=X_NAMES,
    )

    sampler = sample.AdaptiveMetropolisSampler(
        options={
            "show_progress": False,
        },
    )

    result = sample.sample(
        test_problem,
        n_samples=N_SAMPLE_MANY,
        sampler=sampler,
        x0=np.array([0.0]),
    )

    # get log prior values of first chain
    logprior_trace = -result.sample_result.trace_neglogprior[0, :]

    # check that not all entries are zero
    assert (logprior_trace != 0.0).any()

    # get samples of first chain
    samples = result.sample_result.trace_x[0, :, 0]

    # generate ground-truth samples
    rvs = norm.rvs(size=5000, loc=-1.0, scale=np.sqrt(0.7))

    # check sample distribution agreement with the ground-truth
    statistic, pval = ks_2samp(rvs, samples)
    assert statistic < STATISTIC_TOL


def test_samples_cis():
    """
    Test whether :py:func:`pypesto.sample.calculate_ci_mcmc_sample` produces
    percentile-based credibility intervals correctly.
    """
    # load problem
    problem = gaussian_problem()

    # set a sampler
    sampler = sample.MetropolisSampler(
        options={
            "show_progress": False,
        },
    )

    # optimization
    result = optimize.minimize(
        problem=problem,
        n_starts=N_STARTS_FEW,
        progress_bar=False,
    )

    # sample
    result = sample.sample(
        problem=problem,
        sampler=sampler,
        n_samples=N_SAMPLE_SOME,
        result=result,
    )

    # manually set burn in (only for testing!!)
    burn_in = 100
    result.sample_result.burn_in = burn_in

    # get converged chain
    converged_chain = np.asarray(
        result.sample_result.trace_x[0, result.sample_result.burn_in :, :]
    )

    # set confidence levels
    alpha_values = [0.99, 0.95, 0.68]

    # loop over confidence levels
    for alpha in alpha_values:
        # calculate parameter samples confidence intervals
        lb, ub = sample.calculate_ci_mcmc_sample(result, ci_level=alpha)
        # get corresponding percentiles to alpha
        percentiles = 100 * np.array([(1 - alpha) / 2, 1 - (1 - alpha) / 2])
        # check result agreement
        diff = np.percentile(converged_chain, percentiles, axis=0) - [lb, ub]

        assert (diff == 0).all()
        # check if lower bound is smaller than upper bound
        assert (lb < ub).all()
        # check if dimensions agree
        assert lb.shape == ub.shape


def test_dynesty_posterior():
    # define negative log posterior
    posterior_fun = pypesto.Objective(fun=negative_log_posterior)

    # define negative log prior
    prior_fun = pypesto.Objective(fun=negative_log_prior)

    # define pypesto prior object
    prior_object = pypesto.NegLogPriors(objectives=[prior_fun])

    # define pypesto problem using prior object
    test_problem = pypesto.Problem(
        objective=posterior_fun,
        x_priors_defs=prior_object,
        lb=LB_GAUSSIAN,
        ub=UB_GAUSSIAN,
        x_names=X_NAMES,
    )

    # define sampler
    sampler = sample.DynestySampler(
        objective_type=OBJECTIVE_NEGLOGPOST,
        run_args={"maxiter": N_SAMPLE_FEW},
    )  # default

    result = sample.sample(
        problem=test_problem,
        sampler=sampler,
        n_samples=None,
    )

    original_sample_result = sampler.get_original_samples()
    mcmc_sample_result = result.sample_result

    # Nested sampling function values are monotonically increasing
    assert (np.diff(original_sample_result.trace_neglogpost) <= 0).all()
    # MCMC samples are not
    assert not (np.diff(mcmc_sample_result.trace_neglogpost) <= 0).all()


@pytest.mark.flaky(reruns=2)  # sometimes not all chains converge
def test_thermodynamic_integration():
    # test thermodynamic integration
    problem = gaussian_problem()

    # approximation should be better for more chains
    n_chains = 10
    tol = 2
    sampler = sample.ParallelTemperingSampler(
        internal_sampler=sample.AdaptiveMetropolisSampler(),
        options={"show_progress": False, "beta_init": "beta_decay"},
        n_chains=n_chains,
    )

    result = optimize.minimize(
        problem,
        progress_bar=False,
    )

    result = sample.sample(
        problem,
        n_samples=2 * N_SAMPLE_SOME,
        result=result,
        sampler=sampler,
    )

    # compute the log evidence using trapezoid and simpson rule
    log_evidence = sample.evidence.parallel_tempering_log_evidence(
        result, method="trapezoid"
    )
    log_evidence_not_all = sample.evidence.parallel_tempering_log_evidence(
        result, method="trapezoid", use_all_chains=False
    )
    log_evidence_simps = sample.evidence.parallel_tempering_log_evidence(
        result, method="simpson"
    )

    # use steppingstone sampling
    log_evidence_steppingstone = (
        sample.evidence.parallel_tempering_log_evidence(
            result, method="steppingstone"
        )
    )

    # harmonic mean log evidence
    harmonic_evidence = sample.evidence.harmonic_mean_log_evidence(result)
    # compute the log evidence using stabilized harmonic mean
    prior_samples = np.random.uniform(problem.lb, problem.ub, size=100)
    harmonic_stabilized_evidence = sample.evidence.harmonic_mean_log_evidence(
        result=result,
        prior_samples=prior_samples,
        neg_log_likelihood_fun=problem.objective,
    )

    # compute evidence
    evidence = quad(
        lambda x: (
            1 / (problem.ub[0] - problem.lb[0]) * np.exp(gaussian_llh(x))
        ),
        a=problem.lb[0],
        b=problem.ub[0],
    )

    # compare to known value
    assert np.isclose(log_evidence, np.log(evidence[0]), atol=tol)
    assert np.isclose(log_evidence_not_all, np.log(evidence[0]), atol=tol)
    assert np.isclose(log_evidence_simps, np.log(evidence[0]), atol=tol)
    assert np.isclose(
        log_evidence_steppingstone, np.log(evidence[0]), atol=tol
    )
    assert np.isclose(harmonic_evidence, np.log(evidence[0]), atol=tol)
    assert np.isclose(
        harmonic_stabilized_evidence, np.log(evidence[0]), atol=tol
    )


def test_laplace_approximation_log_evidence():
    """Test the laplace approximation of the log evidence."""
    log_evidence_true = 21.2  # approximated by hand

    problem = create_petab_problem()

    # hess
    result = optimize.minimize(
        problem=problem,
        n_starts=N_STARTS_SOME,
        progress_bar=False,
    )
    log_evidence = sample.evidence.laplace_approximation_log_evidence(
        problem, result.optimize_result.x[0]
    )
    assert np.isclose(log_evidence, log_evidence_true, atol=0.1)


@pytest.mark.flaky(reruns=3)
def test_bridge_sampling():
    tol = 2
    # define problem
    objective = Objective(
        fun=lambda x: -gaussian_llh(x),
        grad=gaussian_nllh_grad,
        hess=gaussian_nllh_hess,
    )
    prior_true = NegLogParameterPriors(
        [
            {
                "index": 0,
                "density_fun": lambda x: 1 / (10 + 10),
                "density_dx": lambda x: 0,
                "density_ddx": lambda x: 0,
            },
        ]
    )
    problem = pypesto.Problem(
        objective=AggregatedObjective([objective, prior_true]),
        lb=LB_GAUSSIAN,
        ub=UB_GAUSSIAN,
        x_names=X_NAMES,
    )

    # run optimization and MCMC
    result = optimize.minimize(
        problem, progress_bar=False, n_starts=N_STARTS_SOME
    )
    result = sample.sample(
        problem,
        n_samples=N_SAMPLE_SOME,
        result=result,
    )

    # compute the log evidence using harmonic mean
    bridge_log_evidence = sample.evidence.bridge_sampling_log_evidence(result)
    laplace = sample.evidence.laplace_approximation_log_evidence(
        problem, result.optimize_result.x[0]
    )
    assert np.isclose(bridge_log_evidence, laplace, atol=tol)


def test_bridge_sampling_non_gaussian_exact_evidence():
    """Bridge sampling should recover exact log evidence for non-Gaussian posteriors."""
    from scipy import stats

    from pypesto.result import McmcPtResult, Result

    rng = np.random.default_rng(42)

    # 1D truncated Exponential(1) on [0, 10] with Uniform(0, 10) prior
    true_log_z_1d = float(np.log((1.0 - np.exp(-10.0)) / 10.0))
    u = rng.uniform(0.0, 1.0 - np.exp(-10.0), size=4000)
    samples_1d = (-np.log(1.0 - u)).reshape(1, -1, 1)

    obj_1d = Objective(fun=lambda x: float(x[0]))
    prior_1d = NegLogParameterPriors(
        [
            {
                "index": 0,
                "density_fun": lambda x: (
                    -np.log(10.0) if 0.0 <= x <= 10.0 else -np.inf
                ),
                "density_dx": lambda x: 0.0,
                "density_ddx": lambda x: 0.0,
            }
        ]
    )
    prob_1d = pypesto.Problem(
        objective=AggregatedObjective([obj_1d, prior_1d]),
        lb=[0.0],
        ub=[10.0],
    )
    res_1d = Result(problem=prob_1d)
    res_1d.sample_result = McmcPtResult(
        trace_x=samples_1d,
        trace_neglogpost=samples_1d[:, :, 0] + np.log(10.0),
        trace_neglogprior=np.full((1, 4000), np.log(10.0)),
        betas=np.array([1.0]),
        burn_in=0,
    )
    np.random.seed(0)
    est_1d = sample.evidence.bridge_sampling_log_evidence(
        res_1d, initial_guess_log_evidence=0.0
    )
    assert np.isclose(est_1d, true_log_z_1d, atol=0.05)

    # 5D independent Student-t(df=4) posterior with known log evidence
    d = 5
    true_log_z_5d = -7.5
    t_dist = stats.t(df=4)
    samples_5d = t_dist.rvs(size=(1, 4000, d), random_state=42)
    obj_5d = Objective(
        fun=lambda x: -(true_log_z_5d + float(np.sum(t_dist.logpdf(x))))
    )
    prior_5d = NegLogParameterPriors(
        [
            {
                "index": i,
                "density_fun": lambda x: 0.0,
                "density_dx": lambda x: 0.0,
                "density_ddx": lambda x: 0.0,
            }
            for i in range(d)
        ]
    )
    prob_5d = pypesto.Problem(
        objective=AggregatedObjective([obj_5d, prior_5d]),
        lb=[-100.0] * d,
        ub=[100.0] * d,
    )
    res_5d = Result(problem=prob_5d)
    res_5d.sample_result = McmcPtResult(
        trace_x=samples_5d,
        trace_neglogpost=np.array([[obj_5d(x) for x in samples_5d[0]]]),
        trace_neglogprior=np.zeros((1, 4000)),
        betas=np.array([1.0]),
        burn_in=0,
    )
    np.random.seed(0)
    est_5d = sample.evidence.bridge_sampling_log_evidence(
        res_5d, initial_guess_log_evidence=0.0
    )
    assert np.isclose(est_5d, true_log_z_5d, atol=0.05)


def batch_problem(variant: str) -> tuple[pypesto.Problem, BatchObjective]:
    """A Gaussian problem whose likelihood evaluates batches natively.

    Variants: "plain", "priors" (the objective aggregates the likelihood
    and the priors), and "fixed" (with priors and a fixed parameter).
    """
    likelihood = BatchObjective(mu=[0.0, 1.0])
    if variant == "plain":
        return pypesto.Problem(
            objective=likelihood, lb=[-10, -10], ub=[10, 10]
        ), likelihood
    priors = NegLogParameterPriors(
        [
            get_parameter_prior_dict(0, "normal", [0.0, 2.0]),
            get_parameter_prior_dict(1, "normal", [1.0, 2.0]),
        ]
    )
    return pypesto.Problem(
        objective=AggregatedObjective([likelihood, priors]),
        x_priors_defs=priors,
        lb=[-10, -10],
        ub=[10, 10],
        **(
            {"x_fixed_indices": [1], "x_fixed_vals": [1.0]}
            if variant == "fixed"
            else {}
        ),
    ), likelihood


@pytest.mark.parametrize("variant", ["plain", "priors", "fixed"])
def test_emcee_batch(variant):
    """Emcee evaluates the walkers as batches, also with priors."""
    problem, likelihood = batch_problem(variant)
    nwalkers = 10
    sampler = sample.EmceeSampler(nwalkers=nwalkers)
    np.random.seed(0)
    sampler.initialize(problem, np.full(problem.dim, 0.5))
    n_single = likelihood.counter.n_single
    sampler.sample(n_samples=N_SAMPLE_FEW)

    # no single evaluations; one batch for the initial walkers, then one per
    #  half of the ensemble and step (wide bounds: all proposals inside)
    assert likelihood.counter.n_single == n_single
    batches = likelihood.counter.batches
    assert len(batches) == 1 + 2 * N_SAMPLE_FEW
    assert len(batches[0]) == nwalkers
    assert all(len(batch) == nwalkers // 2 for batch in batches[1:])
    # full parameter vectors, with the fixed parameter
    assert all(batch.shape[1] == 2 for batch in batches)
    if variant == "fixed":
        assert all((batch[:, 1] == 1.0).all() for batch in batches)


@pytest.mark.parametrize("batch", [False, True])
def test_emcee_batch_same_chain(batch):
    """Batches give the chain of point-wise evaluation, for the same seed."""
    if batch:
        problem, _ = batch_problem("priors")
    else:
        problem = gaussian_problem()
    traces = []
    for sampler_args in [{}, {"vectorize": False}]:
        sampler = sample.EmceeSampler(nwalkers=6, sampler_args=sampler_args)
        np.random.seed(0)
        sampler.initialize(problem, np.full(problem.dim, 0.5))
        sampler.sample(n_samples=N_SAMPLE_FEW)
        traces.append(sampler.get_samples())
    np.testing.assert_array_equal(traces[0].trace_x, traces[1].trace_x)
    np.testing.assert_array_equal(
        traces[0].trace_neglogpost, traces[1].trace_neglogpost
    )


def parallel_tempering_sampler(adaptive: bool) -> sample.Sampler:
    """A (adaptive) parallel tempering sampler with three chains."""
    if adaptive:
        return sample.AdaptiveParallelTemperingSampler(
            internal_sampler=sample.AdaptiveMetropolisSampler(),
            options={"show_progress": False},
            n_chains=N_CHAINS,
        )
    return sample.ParallelTemperingSampler(
        internal_sampler=sample.MetropolisSampler(),
        options={"show_progress": False},
        betas=[1, 1e-2, 1e-4],
    )


@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("variant", ["plain", "priors", "fixed"])
def test_parallel_tempering_batch(adaptive, variant):
    """Parallel tempering evaluates the proposals of the chains together."""
    problem, likelihood = batch_problem(variant)
    sampler = parallel_tempering_sampler(adaptive)
    np.random.seed(0)
    sampler.initialize(problem, [np.zeros(problem.dim)] * N_CHAINS)
    n_single = likelihood.counter.n_single
    sampler.sample(n_samples=N_SAMPLE_FEW)

    # no single evaluations, but one batch per iteration of the proposals
    #  inside the bounds (none in the rare iteration where all are outside)
    assert likelihood.counter.n_single == n_single
    batches = likelihood.counter.batches
    assert 0.9 * N_SAMPLE_FEW <= len(batches) <= N_SAMPLE_FEW
    assert all(1 <= len(batch) <= N_CHAINS for batch in batches)
    assert max(len(batch) for batch in batches) == N_CHAINS
    if variant == "fixed":
        assert all((batch[:, 1] == 1.0).all() for batch in batches)

    result = sampler.get_samples()
    assert result.trace_x.shape == (N_CHAINS, N_SAMPLE_FEW + 1, problem.dim)
    assert np.isfinite(result.trace_neglogpost).all()
    if variant != "plain":
        assert np.isfinite(result.trace_neglogprior).all()
        assert (result.trace_neglogprior != 0).any()


def test_parallel_tempering_batch_reproducible():
    """The batch path is reproducible for a seed."""
    traces = []
    for _ in range(2):
        problem, _ = batch_problem("priors")
        sampler = parallel_tempering_sampler(adaptive=True)
        np.random.seed(0)
        sampler.initialize(problem, [np.zeros(problem.dim)] * N_CHAINS)
        sampler.sample(n_samples=N_SAMPLE_FEW)
        traces.append(sampler.get_samples().trace_x)
    np.testing.assert_array_equal(traces[0], traces[1])


def test_parallel_tempering_pointwise_unchanged(monkeypatch):
    """Without native batches, the chains are evaluated point by point."""

    def fail(*args, **kwargs):
        raise AssertionError("call_batch must not be used")

    monkeypatch.setattr(pypesto.ObjectiveBase, "call_batch", fail)
    sampler = parallel_tempering_sampler(adaptive=True)
    sampler.initialize(gaussian_problem(), np.zeros(1))
    sampler.sample(n_samples=N_SAMPLE_FEW)


def test_parallel_tempering_batch_ground_truth():
    """The batch path samples the correct distribution."""
    problem = pypesto.Problem(
        objective=BatchObjective(mu=[0.0]), lb=LB_GAUSSIAN, ub=UB_GAUSSIAN
    )
    sampler = parallel_tempering_sampler(adaptive=True)
    np.random.seed(0)
    result = sample.sample(
        problem, n_samples=N_SAMPLE_MANY, sampler=sampler, x0=np.zeros(1)
    )
    assert problem.objective.counter.batches
    samples = result.sample_result.trace_x[0].flatten()
    statistic, _ = kstest(samples, "norm")
    assert statistic < STATISTIC_TOL
