"""Test the sbmlsim-core interface."""

import copy
import io
import logging
import pickle

import benchmark_models_petab as models
import numpy as np
import pandas as pd
import petab.v1 as petab
import pytest
from petab import v2

import pypesto
import pypesto.optimize
import pypesto.petab
from pypesto.C import MODE_RES
from pypesto.objective.sbmlsim import (
    SbmlsimInnerCalculator,
    SbmlsimObjective,
    petab_files,
)
from pypesto.objective.sbmlsim.sbmlsim import _dlinear
from pypesto.petab.objective_creator import SbmlsimObjectiveCreator

sbmlsim_core = pytest.importorskip("sbmlsim_core")
petabtests = pytest.importorskip("petabtests")

logger = logging.getLogger(__name__)

RTOL = 1e-10
ATOL = 1e-12


def sbmlsim_objective(problem: pypesto.Problem) -> SbmlsimObjective:
    """Get the sbmlsim-core objective of a problem, without its priors."""
    for objective in getattr(
        problem.objective, "_objectives", [problem.objective]
    ):
        if isinstance(objective, SbmlsimObjective):
            return objective
    raise AssertionError("The problem has no sbmlsim-core objective.")


@pytest.mark.parametrize(
    "case, version",
    [
        (case, version)
        for version in ("v1.0.0", "v2.0.0")
        for case in petabtests.get_cases(format_="sbml", version=version)
    ],
)
# the conversion of a v1 case with a log10-transformed observable says how it
# converts it
@pytest.mark.filterwarnings(
    "ignore:PEtab v2 does not support log10-transformed observables"
)
def test_petab_case(case, version):
    """The log-likelihood of every case of the PEtab test suite."""
    case = petabtests.test_id_str(case)
    case_dir = petabtests.get_case_dir(case, "sbml", version)
    solution = petabtests.load_solution(case, format="sbml", version=version)
    yaml_file = case_dir / petabtests.problem_yaml_name(case)

    importer = pypesto.petab.PetabImporter.from_yaml(
        yaml_file, simulator_type="sbmlsim"
    )
    objective = importer.create_objective_creator(
        simulator_type="sbmlsim"
    ).create_objective(relative_tolerance=RTOL, absolute_tolerance=ATOL)
    if version == "v1.0.0":
        x = importer.petab_problem.x_nominal_scaled
    else:
        x = importer.petab_problem.x_nominal

    llh = -objective(np.asarray(x, dtype=float))
    assert petabtests.evaluate_llh(
        llh, solution[petabtests.LLH], solution[petabtests.TOL_LLH]
    ), f"Case {version}/{case}: llh {llh}, expected {solution['llh']}"


@pytest.fixture(scope="module")
def boehm():
    """The pyPESTO problem of Boehm_JProteomeRes2014 with sbmlsim-core."""
    petab_problem = petab.Problem.from_yaml(
        models.get_problem_yaml_path("Boehm_JProteomeRes2014")
    )
    importer = pypesto.petab.PetabImporter(
        petab_problem, simulator_type="sbmlsim"
    )
    problem = importer.create_problem(
        relative_tolerance=RTOL, absolute_tolerance=ATOL
    )
    x = problem.get_reduced_vector(np.asarray(petab_problem.x_nominal_scaled))
    return problem, x


def test_nominal_value(boehm):
    """The negative log-likelihood of Boehm at its nominal values."""
    problem, x = boehm
    assert problem.objective(x) == pytest.approx(138.22199, abs=1e-4)


def test_fix_and_unfix_parameters(boehm):
    """Estimated parameters can be fixed and unfixed in the pyPESTO problem.

    Parameters which the PEtab problem does not estimate are simulated at
    their nominal values: they must stay fixed at them.
    """
    problem, x = boehm
    problem = copy.deepcopy(problem)
    fval_nominal, grad_nominal = problem.objective(x, sensi_orders=(0, 1))

    # fix an estimated parameter at another value, and unfix it again
    index = problem.x_names.index("k_phos")
    free_index = problem.x_free_indices.index(index)
    x_other = x.copy()
    x_other[free_index] += 0.1
    fval_other, grad_other = problem.objective(x_other, sensi_orders=(0, 1))
    assert fval_other != pytest.approx(fval_nominal, rel=1e-6)

    problem.fix_parameters(index, x_other[free_index])
    assert problem.dim == x.size - 1
    fval, grad = problem.objective(
        np.delete(x_other, free_index), sensi_orders=(0, 1)
    )
    assert fval == pytest.approx(fval_other, rel=1e-12)
    assert grad == pytest.approx(np.delete(grad_other, free_index), rel=1e-10)

    problem.unfix_parameters(index)
    assert problem.dim == x.size
    fval, grad = problem.objective(x, sensi_orders=(0, 1))
    assert fval == pytest.approx(fval_nominal, rel=1e-12)
    assert grad == pytest.approx(grad_nominal, rel=1e-10)

    # parameters which the PEtab problem does not estimate may be fixed
    # again at their nominal values
    fixed = problem.x_names.index("ratio")
    assert fixed in problem.x_fixed_indices
    problem.fix_parameters(fixed, 0.693)
    fval, _ = problem.objective(x, sensi_orders=(0, 1))
    assert fval == pytest.approx(fval_nominal, rel=1e-12)

    # but not at other values, and they cannot be unfixed
    with pytest.raises(ValueError, match=r"ratio = 0.5 \(nominal 0.693\)"):
        copy.deepcopy(problem).fix_parameters(fixed, 0.5)
    with pytest.raises(ValueError, match=r"\['ratio'\] are not estimated"):
        copy.deepcopy(problem).unfix_parameters(fixed)


def test_parameters_which_petab_does_not_estimate(boehm):
    """The full parameter vector holds the nominal values of the parameters
    which the PEtab problem does not estimate.

    An objective called with the full vector, such as the sbmlsim objective
    in an aggregated objective with priors, checks this at every call.
    """
    problem, x = boehm
    objective = (
        pypesto.petab.PetabImporter(
            petab.Problem.from_yaml(
                models.get_problem_yaml_path("Boehm_JProteomeRes2014")
            ),
            simulator_type="sbmlsim",
        )
        .create_objective_creator(simulator_type="sbmlsim")
        .create_objective(relative_tolerance=RTOL, absolute_tolerance=ATOL)
    )
    x_full = problem.get_full_vector(x)
    assert objective(x_full) == pytest.approx(problem.objective(x), rel=1e-12)

    x_full[problem.x_names.index("ratio")] = 0.5
    with pytest.raises(ValueError, match="ratio = 0.5"):
        objective(x_full)
    with pytest.raises(ValueError, match="ratio = 0.5"):
        objective.simulate(x_full)


def test_gradient_and_residuals(boehm):
    """The derivatives are the ones of the function values."""
    problem, x = boehm
    objective = problem.objective
    fval, grad, hess = objective(x, sensi_orders=(0, 1, 2))
    res, sres = objective(x, sensi_orders=(0, 1), mode=MODE_RES)

    offset = sbmlsim_objective(problem).cost_offset
    assert fval == pytest.approx(0.5 * res @ res - offset, rel=1e-12)
    assert grad == pytest.approx(sres.T @ res, rel=1e-10)
    assert hess == pytest.approx(sres.T @ sres, rel=1e-10)

    # a central difference along the gradient direction
    direction = grad / np.linalg.norm(grad)
    eps = 1e-4
    slope = (
        objective(x + eps * direction) - objective(x - eps * direction)
    ) / (2 * eps)
    assert slope == pytest.approx(grad @ direction, rel=1e-3)


def test_parameter_scales():
    """A PEtab v2 problem on another scale than the one of sbmlsim-core."""
    petab_problem = v2.Problem.from_yaml(
        petabtests.get_case_dir("0001", "sbml", "v2.0.0")
        / petabtests.problem_yaml_name("0001")
    )
    x_ids = petab_problem.x_free_ids
    # the parameters which can be on a logarithmic scale, sbmlsim-core
    # searches all of them on linear scale (their lower bound is zero)
    positive = [
        x_id
        for x_id, value in zip(
            x_ids, petab_problem.x_nominal_free, strict=True
        )
        if value > 0
    ]
    results = {}
    for scales in (
        {},
        dict.fromkeys(positive, "log10"),
        dict.fromkeys(positive, "log"),
    ):
        importer = pypesto.petab.PetabImporter(
            petab_problem, simulator_type="sbmlsim", parameter_scales=scales
        )
        problem = importer.create_problem(
            relative_tolerance=RTOL, absolute_tolerance=ATOL
        )
        values = np.asarray(petab_problem.x_nominal_free, dtype=float)
        x = np.array(
            [
                petab.scale(value, scales.get(x_id, "lin"))
                for x_id, value in zip(x_ids, values, strict=True)
            ]
        )
        fval, grad = problem.objective(x, sensi_orders=(0, 1))
        # back to linear scale by the chain rule
        dx_dp = np.array(
            [
                1 / _dlinear(p, scales.get(x_id, "lin"))
                for x_id, p in zip(x_ids, values, strict=True)
            ]
        )
        results[tuple(scales.values())] = (fval, grad * dx_dp)
    (fval_lin, grad_lin), *others = results.values()
    for fval, grad in others:
        assert fval == pytest.approx(fval_lin, rel=1e-12)
        assert grad == pytest.approx(grad_lin, rel=1e-8)


def test_finite_differences(boehm):
    """The gradients of finite differences approximate the sensitivities.

    The central differences are exact to the square of their step, the
    forward differences only to their step, which is the size of the
    gradient close to an optimum.
    """
    problem, x = boehm
    grad = problem.objective(x, sensi_orders=(1,))
    importer = pypesto.petab.PetabImporter(
        petab.Problem.from_yaml(
            models.get_problem_yaml_path("Boehm_JProteomeRes2014")
        ),
        simulator_type="sbmlsim",
    )
    errors = {}
    for jacobian in ("central_differences", "difference_quotient"):
        differences = importer.create_problem(
            jacobian=jacobian, relative_tolerance=RTOL, absolute_tolerance=ATOL
        )
        objective = sbmlsim_objective(differences)
        assert objective.fit_problem.jacobian_of == jacobian
        grad_differences = differences.objective(x, sensi_orders=(1,))
        errors[jacobian] = np.abs(grad_differences - grad).max()

    # relative to the largest entry, as some entries are close to zero
    scale = np.abs(grad).max()
    assert errors["central_differences"] < 1e-2 * scale
    assert errors["central_differences"] < errors["difference_quotient"] / 50


def test_sensitivities_across_events_and_discontinuities():
    """The sensitivities of a model with discontinuities are its gradient.

    Weber_BMC2015 switches its inputs on with a ``piecewise`` of the time,
    after a pre-equilibration: its gradient agrees with the central
    differences of the objective function.
    """
    importer = pypesto.petab.PetabImporter(
        petab.Problem.from_yaml(models.get_problem_yaml_path("Weber_BMC2015")),
        simulator_type="sbmlsim",
    )
    gradients = {}
    for jacobian in ("sensitivities", "central_differences"):
        problem = importer.create_problem(
            jacobian=jacobian, relative_tolerance=RTOL, absolute_tolerance=ATOL
        )
        assert sbmlsim_objective(problem).fit_problem.jacobian_of == jacobian
        x = problem.get_reduced_vector(
            np.asarray(importer.petab_problem.x_nominal_scaled)
        )
        gradients[jacobian] = problem.objective(x, sensi_orders=(1,))

    grad = gradients["sensitivities"]
    error = np.abs(gradients["central_differences"] - grad).max()
    assert error < 1e-2 * np.abs(grad).max()


DELAY_MODEL = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="delayed">
    <listOfParameters>
      <parameter id="x" value="1" constant="false"/>
      <parameter id="k" value="0.5" constant="true"/>
    </listOfParameters>
    <listOfRules>
      <rateRule variable="x"><math xmlns="http://www.w3.org/1998/Math/MathML">
        <apply><times/><cn>-1</cn><ci>k</ci><apply>
          <csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/delay">delay</csymbol>
          <ci>x</ci><cn>1</cn></apply></apply></math></rateRule>
    </listOfRules>
  </model>
</sbml>"""


def delay_files() -> dict[str, bytes]:
    """A PEtab v2 problem of x' = -k x(t - 1), a delay."""
    return {
        **blowup_files(),
        "problem.yaml": (
            b"format_version: 2.0.0\n"
            b"parameter_files: [parameters.tsv]\n"
            b"model_files:\n  delayed: {location: model.xml, language: sbml}\n"
            b"observable_files: [observables.tsv]\n"
            b"measurement_files: [measurements.tsv]\n"
        ),
        "model.xml": DELAY_MODEL.encode(),
        "measurements.tsv": (
            b"observableId\ttime\tmeasurement\nobs_x\t1\t0.6\nobs_x\t3\t0.2\n"
        ),
    }


def test_finite_differences_where_sensitivities_are_refused(caplog):
    """A model with a delay has derivatives of central differences."""
    with caplog.at_level(logging.WARNING):
        objective = SbmlsimObjective(
            delay_files(), "problem.yaml", x_scales=["lin"]
        )
    assert objective.fit_problem.jacobian_of == "central_differences"
    assert any("sensitivities" in r.getMessage() for r in caplog.records)
    with pytest.raises(Exception, match="sensitivities"):
        SbmlsimObjective(
            delay_files(),
            "problem.yaml",
            x_scales=["lin"],
            jacobian="sensitivities",
        )

    # the central differences approximate the derivative of the objective
    x = np.array([0.5])
    grad = objective(x, sensi_orders=(1,))
    h = 1e-5
    fd = (objective(x + h) - objective(x - h)) / (2 * h)
    assert grad == pytest.approx(fd, rel=1e-4)

    # a pickled copy builds the differences right away, without a warning
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        unpickled = pickle.loads(pickle.dumps(objective))  # noqa: S301
    assert unpickled.fit_problem.jacobian_of == "central_differences"
    assert not caplog.records


def test_copy_and_pickle(boehm):
    """Copies share the compiled problem, pickles compile it again."""
    problem, x = boehm
    objective = sbmlsim_objective(problem)

    copied = copy.deepcopy(objective)
    assert copied.fit_problem is objective.fit_problem
    assert copied(x) == objective(x)
    assert objective.__deepcopy__().fit_problem is objective.fit_problem

    unpickled = pickle.loads(pickle.dumps(objective))  # noqa: S301
    assert unpickled.fit_problem is not objective.fit_problem
    assert unpickled(x) == objective(x)


BLOWUP_MODEL = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="blowup">
    <listOfParameters>
      <parameter id="x" value="1" constant="false"/>
      <parameter id="k" value="0.1" constant="true"/>
    </listOfParameters>
    <listOfRules>
      <rateRule variable="x"><math xmlns="http://www.w3.org/1998/Math/MathML">
        <apply><times/><ci>k</ci><ci>x</ci><ci>x</ci></apply></math></rateRule>
    </listOfRules>
  </model>
</sbml>"""


def blowup_files() -> dict[str, bytes]:
    """A PEtab v2 problem of x' = k x^2, which explodes at t = 1/k."""
    return {
        "problem.yaml": (
            b"format_version: 2.0.0\n"
            b"parameter_files: [parameters.tsv]\n"
            b"model_files:\n  blowup: {location: model.xml, language: sbml}\n"
            b"observable_files: [observables.tsv]\n"
            b"measurement_files: [measurements.tsv]\n"
        ),
        "model.xml": BLOWUP_MODEL.encode(),
        "observables.tsv": (
            b"observableId\tobservableFormula\tnoiseFormula\nobs_x\tx\t0.1\n"
        ),
        "measurements.tsv": (
            b"observableId\ttime\tmeasurement\nobs_x\t1\t1.1\nobs_x\t5\t1.5\n"
        ),
        "parameters.tsv": (
            b"parameterId\tlowerBound\tupperBound\tnominalValue\testimate\n"
            b"k\t0.01\t10\t0.1\ttrue\n"
        ),
    }


def test_failed_simulation():
    """A failed integration is an infinite function value."""
    objective = SbmlsimObjective(
        blowup_files(), "problem.yaml", x_scales=["lin"]
    )
    fval, grad = objective(np.array([0.1]), sensi_orders=(0, 1))
    assert np.isfinite(fval)
    assert np.all(np.isfinite(grad))

    # the solution explodes at t = 1 / k = 0.5, before the measurement at 5
    fval, grad = objective(np.array([2.0]), sensi_orders=(0, 1))
    assert fval == np.inf
    assert np.all(np.isnan(grad))
    res = objective(np.array([2.0]), sensi_orders=(0,), mode=MODE_RES)
    assert np.all(np.isnan(res))


DECAY_MODEL = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="decay">
    <listOfParameters>
      <parameter id="x" value="1" constant="false"/>
      <parameter id="k" value="0.5" constant="true"/>
    </listOfParameters>
    <listOfRules>
      <rateRule variable="x"><math xmlns="http://www.w3.org/1998/Math/MathML">
        <apply><times/><cn>-1</cn><ci>k</ci><ci>x</ci></apply></math></rateRule>
    </listOfRules>
  </model>
</sbml>"""


def decay_files() -> dict[str, bytes]:
    """A PEtab v2 problem of x' = -k x, x(0) = 1 or 2 in two experiments.

    Two observables, ``x`` and ``2 x``, which the experiments measure at
    different times, so not every observable is measured at every time of
    an experiment.
    """
    return {
        "problem.yaml": (
            b"format_version: 2.0.0\n"
            b"parameter_files: [parameters.tsv]\n"
            b"model_files:\n  decay: {location: model.xml, language: sbml}\n"
            b"observable_files: [observables.tsv]\n"
            b"measurement_files: [measurements.tsv]\n"
            b"condition_files: [conditions.tsv]\n"
            b"experiment_files: [experiments.tsv]\n"
        ),
        "model.xml": DECAY_MODEL.encode(),
        "observables.tsv": (
            b"observableId\tobservableFormula\tnoiseFormula\n"
            b"obs_x\tx\t0.1\n"
            b"obs_2x\t2 * x\t0.2\n"
        ),
        "conditions.tsv": (
            b"conditionId\ttargetId\ttargetValue\nlow\tx\t1\nhigh\tx\t2\n"
        ),
        "experiments.tsv": (
            b"experimentId\ttime\tconditionId\n"
            b"e_low\t0\tlow\n"
            b"e_high\t0\thigh\n"
        ),
        "measurements.tsv": (
            b"observableId\texperimentId\ttime\tmeasurement\n"
            b"obs_x\te_low\t1\t0.6\n"
            b"obs_x\te_low\t2\t0.4\n"
            b"obs_2x\te_low\t2\t0.7\n"
            b"obs_x\te_high\t1\t1.2\n"
            b"obs_2x\te_high\t3\t0.9\n"
        ),
        "parameters.tsv": (
            b"parameterId\tlowerBound\tupperBound\tnominalValue\testimate\n"
            b"k\t0.01\t10\t0.5\ttrue\n"
        ),
    }


def test_simulate():
    """The simulation of the PEtab problem at a parameter vector."""
    objective = SbmlsimObjective(
        decay_files(),
        "problem.yaml",
        x_scales=["lin"],
        relative_tolerance=RTOL,
        absolute_tolerance=ATOL,
    )
    x = np.array([0.5])
    evaluation = objective.simulate(x)
    assert evaluation["llh"] == pytest.approx(-objective(x), rel=1e-12)
    # x(t) = x0 exp(-k t) at the measurements: observable, x0, time
    expected = [
        factor * x0 * np.exp(-x[0] * t)
        for factor, x0, t in [
            (1, 1, 1),
            (1, 1, 2),
            (2, 1, 2),
            (1, 2, 1),
            (2, 2, 3),
        ]
    ]
    np.testing.assert_allclose(evaluation["simulated"], expected, rtol=1e-8)
    table = pd.read_csv(io.StringIO(evaluation["simulation_table"]), sep="\t")
    np.testing.assert_allclose(table["simulation"], expected, rtol=1e-8)
    assert (
        objective.simulate(x, simulation_table=False).get("simulation_table")
        is None
    )


def test_objective_arguments():
    """The arguments of an objective are checked, and default to PEtab."""
    objective = SbmlsimObjective(decay_files(), "problem.yaml")
    # the parameters and the scales of the PEtab problem
    assert objective.x_ids == ["k"]
    assert objective.x_scales == list(objective.fit_problem.scales)
    # parameters without scales are on linear scale
    assert SbmlsimObjective(
        decay_files(), "problem.yaml", x_ids=["k"]
    ).x_scales == ["lin"]
    config = objective.get_config()
    assert config["jacobian"] == objective.fit_problem.jacobian_of
    assert config["sbmlsim_core_version"]
    assert objective.check_sensi_orders((), MODE_RES)
    assert not objective.check_sensi_orders((2,), MODE_RES)
    assert objective.check_mode(MODE_RES)

    with pytest.raises(ValueError, match="`jacobian` must be one of"):
        SbmlsimObjective(decay_files(), "problem.yaml", jacobian="exact")
    with pytest.raises(ValueError, match="`x_scales` has 2 entries"):
        SbmlsimObjective(
            decay_files(), "problem.yaml", x_ids=["k"], x_scales=["lin"] * 2
        )
    with pytest.raises(ValueError, match="Unknown parameter scales"):
        SbmlsimObjective(decay_files(), "problem.yaml", x_scales=["ln"])
    with pytest.raises(ValueError, match="missing from `x_ids`"):
        SbmlsimObjective(
            decay_files(), "problem.yaml", x_ids=["other"], x_scales=["lin"]
        )
    with pytest.raises(ValueError, match=r"not parameters .*\['other'\]"):
        SbmlsimObjective(decay_files(), "problem.yaml", x_ids=["k", "other"])
    with pytest.raises(TypeError, match="Expected a PEtab v1 or v2 problem"):
        petab_files("problem.yaml")


def test_derivative_of_the_scales():
    """The derivative of a linear value with respect to its scaled value."""
    p, h = 0.3, 1e-6
    for x_scale in ("lin", "log", "log10"):
        value = petab.scale(p, x_scale)
        assert _dlinear(p, x_scale) == pytest.approx(
            (
                petab.unscale(value + h, x_scale)
                - petab.unscale(value - h, x_scale)
            )
            / (2 * h),
            rel=1e-8,
        )


def test_failure_of_every_order():
    """A failed integration is NaN in every derivative and residual."""
    objective = SbmlsimObjective(
        blowup_files(), "problem.yaml", x_scales=["lin"]
    )
    x = np.array([2.0])
    _, _, hess = objective(x, sensi_orders=(0, 1, 2))
    assert np.all(np.isnan(hess))
    res, sres = objective(x, sensi_orders=(0, 1), mode=MODE_RES)
    assert np.all(np.isnan(res))
    assert sres.shape == (objective.fit_problem.n_residuals, 1)
    assert np.all(np.isnan(sres))


def test_importer_of_sbmlsim(boehm):
    """The importer creates sbmlsim-core objectives, and only them."""
    petab_problem = petab.Problem.from_yaml(
        models.get_problem_yaml_path("Boehm_JProteomeRes2014")
    )
    importer = pypesto.petab.PetabImporter(
        petab_problem, simulator_type="sbmlsim"
    )
    objective = importer.create_objective_creator(
        simulator_type="sbmlsim"
    ).create_objective(relative_tolerance=RTOL, absolute_tolerance=ATOL)
    assert isinstance(objective, SbmlsimObjective)
    problem, x = boehm
    assert objective(problem.get_full_vector(x)) == pytest.approx(
        sbmlsim_objective(problem)(x), rel=1e-12
    )

    v2_problem = v2.Problem.from_yaml(
        petabtests.get_case_dir("0001", "sbml", "v2.0.0")
        / petabtests.problem_yaml_name("0001")
    )
    with pytest.raises(ValueError, match="'amici' and 'sbmlsim'"):
        pypesto.petab.PetabImporter(v2_problem).create_objective_creator(
            simulator_type="roadrunner"
        )


@pytest.fixture(scope="module")
def boehm_hierarchical():
    """The hierarchical and the full problem of Boehm with relative data.

    Offsets, scalings and sigmas, as in the tests of the hierarchical
    optimization with AMICI.
    """
    from pypesto.testing.examples import (
        get_Boehm_JProteomeRes2014_hierarchical_petab_corrected_bounds,
    )

    petab_problem = (
        get_Boehm_JProteomeRes2014_hierarchical_petab_corrected_bounds()
    )
    problems = {}
    for hierarchical in (True, False):
        importer = pypesto.petab.PetabImporter(
            petab_problem, simulator_type="sbmlsim", hierarchical=hierarchical
        )
        problems[hierarchical] = importer.create_problem(
            relative_tolerance=RTOL, absolute_tolerance=ATOL
        )
    return petab_problem, problems[True], problems[False]


def test_hierarchical_objective(boehm_hierarchical):
    """The hierarchical objective is the full one at the inner optimum."""
    petab_problem, problem, full = boehm_hierarchical
    assert isinstance(problem, pypesto.problem.HierarchicalProblem)
    objective = sbmlsim_objective(problem)
    assert objective.hierarchical and not sbmlsim_objective(full).hierarchical
    inner_ids = [
        f"{kind}_{observable_id}"
        for kind in ("offset", "scaling")
        for observable_id in ("pSTAT5A_rel", "pSTAT5B_rel", "rSTAT5A_rel")
    ] + ["sd_pSTAT5A_rel", "sd_pSTAT5B_rel", "sd_rSTAT5A_rel"]
    assert sorted(problem.inner_x_names) == sorted(inner_ids)
    assert not set(inner_ids) & set(problem.x_names)
    assert set(problem.x_names) | set(inner_ids) == set(full.x_names)
    assert sorted(problem.relative_observable_ids) == [
        "pSTAT5A_rel",
        "pSTAT5B_rel",
        "rSTAT5A_rel",
    ]
    assert problem.semiquant_observable_ids is None
    assert problem.inner_scales == ["lin"] * len(inner_ids)
    bounds = {
        x_id: (lb, ub)
        for x_id, lb, ub in zip(
            problem.inner_x_names,
            problem.inner_lb,
            problem.inner_ub,
            strict=True,
        )
    }
    assert bounds["sd_pSTAT5A_rel"] == (0.0, np.inf)
    assert bounds["offset_pSTAT5A_rel"] == (-100.0, 100.0)

    x = problem.get_reduced_vector(
        np.asarray(
            [
                petab_problem.x_nominal_scaled[petab_problem.x_ids.index(x_id)]
                for x_id in problem.x_names
            ]
        )
    )
    ret = problem.objective(x, sensi_orders=(0, 1), return_dict=True)
    inner = dict(
        zip(
            problem.inner_x_names, ret[pypesto.C.INNER_PARAMETERS], strict=True
        )
    )
    # the full problem at the inner optimum
    values = dict(
        zip(problem.x_names, problem.get_full_vector(x), strict=True)
    )
    values.update(inner)
    x_full = full.get_reduced_vector(
        np.asarray([values[x_id] for x_id in full.x_names])
    )
    fval, grad = full.objective(x_full, sensi_orders=(0, 1))
    assert ret[pypesto.C.FVAL] == pytest.approx(fval, rel=1e-10)
    outer = [
        full.x_free_indices.index(full.x_names.index(x_id))
        for x_id in np.asarray(problem.x_names)[problem.x_free_indices]
    ]
    # the envelope theorem: the gradient of the outer parameters is the
    # partial one, and the one of the inner parameters vanishes, to the
    # tolerances of the integrator
    scale = np.abs(grad).max()
    assert ret[pypesto.C.GRAD] == pytest.approx(
        grad[outer], rel=1e-6, abs=1e-6 * scale
    )
    inner_free = np.setdiff1d(np.arange(len(grad)), outer)
    assert np.abs(grad[inner_free]).max() < 1e-6 * scale
    # the inner parameters are their closed form: a fit of the full problem
    # in them does not lower the objective
    assert fval <= min(
        full.objective(x_full + step)
        for step in 1e-3 * np.eye(len(x_full))[inner_free]
    )
    # residuals of the same profile
    res = problem.objective(x, sensi_orders=(0,), mode=MODE_RES)
    assert 0.5 * res @ res - objective.cost_offset == pytest.approx(fval)
    # the simulation at the inner optimum
    evaluation = objective.simulate(problem.get_full_vector(x))
    assert -evaluation["llh"] == pytest.approx(fval)


# the conversion of the problem to PEtab v2 says how it converts its scales
@pytest.mark.filterwarnings("ignore:Parameter scales are not supported")
def test_hierarchical_petab_v2(boehm_hierarchical):
    """A hierarchical PEtab v2 problem is the one of PEtab v1."""
    from pypesto.testing.examples import (
        get_Boehm_JProteomeRes2014_hierarchical_petab_v2,
    )

    _, problem, _ = boehm_hierarchical
    importer = pypesto.petab.PetabImporter(
        get_Boehm_JProteomeRes2014_hierarchical_petab_v2(),
        simulator_type="sbmlsim",
        hierarchical=True,
    )
    problem_v2 = importer.create_problem(
        relative_tolerance=RTOL, absolute_tolerance=ATOL
    )
    assert isinstance(problem_v2, pypesto.problem.HierarchicalProblem)
    assert sorted(problem_v2.inner_x_names) == sorted(problem.inner_x_names)
    # the same point, on the scales of each problem
    x_v1 = problem.get_reduced_vector(np.zeros(problem.dim_full))
    values = dict(
        zip(problem.x_names, problem.get_full_vector(x_v1), strict=True)
    )
    x_v2 = problem_v2.get_reduced_vector(
        np.asarray(
            [
                (
                    10 ** values[x_id]
                    if problem.x_scales[problem.x_names.index(x_id)] == "log10"
                    else values[x_id]
                )
                for x_id in problem_v2.x_names
            ]
        )
    )
    ret_v1 = problem.objective(x_v1, return_dict=True)
    ret_v2 = problem_v2.objective(x_v2, return_dict=True)
    assert ret_v2[pypesto.C.FVAL] == pytest.approx(
        ret_v1[pypesto.C.FVAL], rel=1e-8
    )
    inner_v1 = dict(
        zip(
            problem.inner_x_names,
            ret_v1[pypesto.C.INNER_PARAMETERS],
            strict=True,
        )
    )
    inner_v2 = dict(
        zip(
            problem_v2.inner_x_names,
            ret_v2[pypesto.C.INNER_PARAMETERS],
            strict=True,
        )
    )
    assert inner_v2 == pytest.approx(inner_v1, rel=1e-6)


def test_hierarchical_refusals(boehm_hierarchical):
    """Non-quantitative data and mismatched inner parameters are refused."""
    from pypesto.C import MEASUREMENT_TYPE

    petab_problem, problem, _ = boehm_hierarchical
    ordinal = copy.deepcopy(petab_problem)
    ordinal.measurement_df[MEASUREMENT_TYPE] = "ordinal"
    with pytest.raises(NotImplementedError, match="not supported by the 'sbm"):
        SbmlsimObjectiveCreator(ordinal, hierarchical=True)
    with pytest.raises(NotImplementedError, match="not supported by the 'sbm"):
        pypesto.petab.PetabImporter(
            ordinal,
            simulator_type="sbmlsim",
            hierarchical=True,
            validate_petab_hierarchical=False,
        ).create_objective_creator("sbmlsim")
    with pytest.raises(ValueError, match="offsets, scalings and sigmas"):
        SbmlsimInnerCalculator({"a": "ordinal"}, [0.0], [1.0], ["lin"])
    with pytest.raises(ValueError, match="one entry per inner parameter"):
        SbmlsimInnerCalculator({"a": "offset"}, [0.0], [1.0], [])
    # the inner parameters of the calculator are the ones of sbmlsim-core
    objective = sbmlsim_objective(problem)
    files, yaml = petab_files(petab_problem)
    calculator = copy.deepcopy(objective.calculator)
    del calculator.inner_parameter_types["sd_pSTAT5A_rel"]
    with pytest.raises(ValueError, match="not the ones sbmlsim-core solves"):
        SbmlsimObjective(
            files,
            yaml,
            x_ids=objective.x_ids,
            x_scales=objective.x_scales,
            calculator=calculator,
        )
    with pytest.raises(ValueError, match="are no parameters of the objective"):
        SbmlsimObjective(
            files,
            yaml,
            x_ids=[*objective.x_ids, "sd_pSTAT5A_rel"],
            x_scales=[*objective.x_scales, "lin"],
            calculator=objective.calculator,
        )


def test_hierarchical_inner_parameter_scales(boehm_hierarchical):
    """The inner parameters are on their scales, as pyPESTO's solvers give."""
    petab_problem, problem, _ = boehm_hierarchical
    objective = sbmlsim_objective(problem)
    calculator = copy.deepcopy(objective.calculator)
    calculator.scales = [
        "log10" if x_id.startswith("scaling_") else scale
        for x_id, scale in zip(
            calculator.get_inner_par_ids(), calculator.scales, strict=True
        )
    ]
    files, yaml = petab_files(petab_problem)
    scaled = SbmlsimObjective(
        files,
        yaml,
        x_ids=objective.x_ids,
        x_scales=objective.x_scales,
        calculator=calculator,
    )
    x = np.zeros(problem.dim)
    linear = problem.objective(x, return_dict=True)[pypesto.C.INNER_PARAMETERS]
    values = scaled(problem.get_full_vector(x), return_dict=True)[
        pypesto.C.INNER_PARAMETERS
    ]
    expected = [
        np.log10(value) if scale == "log10" else value
        for value, scale in zip(linear, calculator.scales, strict=True)
    ]
    assert values == pytest.approx(expected, rel=1e-12)


def test_hierarchical_optimization(boehm_hierarchical):
    """The optimizers of pyPESTO return the inner parameters of every start."""
    import matplotlib.pyplot as plt

    import pypesto.visualize

    fides = pytest.importorskip("fides")

    petab_problem, problem, _ = boehm_hierarchical
    problem = copy.deepcopy(problem)
    # starts next to the nominal values, away from the plateaus where the
    # simulations of an observable are constant
    x0 = problem.get_reduced_vector(
        np.asarray(
            [
                petab_problem.x_nominal_scaled[petab_problem.x_ids.index(x_id)]
                for x_id in problem.x_names
            ]
        )
    )
    rng = np.random.default_rng(0)
    problem.set_x_guesses(
        [
            problem.get_full_vector(
                np.clip(
                    x0 + rng.normal(0, 0.2, x0.size), problem.lb, problem.ub
                )
            )
            for _ in range(2)
        ]
    )
    for optimizer in (
        pypesto.optimize.ScipyOptimizer(
            method="L-BFGS-B", options={"maxiter": 5}
        ),
        pypesto.optimize.FidesOptimizer(
            hessian_update=fides.BFGS(),
            options={"maxiter": 5},
            verbose=logging.ERROR,
        ),
    ):
        result = pypesto.optimize.minimize(
            problem=problem,
            optimizer=optimizer,
            n_starts=2,
            engine=pypesto.engine.SingleCoreEngine(),
            progress_bar=False,
        )
        for run in result.optimize_result.list:
            fval0 = problem.objective(problem.get_reduced_vector(run.x0))
            assert np.isfinite(run.fval) and run.fval < fval0
            # the inner parameters at the optimum of the start
            ret = problem.objective(
                problem.get_reduced_vector(run.x), return_dict=True
            )
            # the optimizer evaluates with sensitivities, which take the
            # steps their error test needs, so the simulations, and the
            # inner parameters solved from them, agree to the tolerances of
            # the integrator
            assert run[pypesto.C.INNER_PARAMETERS] == pytest.approx(
                ret[pypesto.C.INNER_PARAMETERS], rel=1e-7
            )
            assert run.fval == pytest.approx(ret[pypesto.C.FVAL], rel=1e-9)
    ax = pypesto.visualize.parameters(result, plot_inner_parameters=True)
    labels = [label.get_text() for label in ax.get_yticklabels()]
    assert "sd_pSTAT5A_rel" in " ".join(labels)
    plt.close("all")
